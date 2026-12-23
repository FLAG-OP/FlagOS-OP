# scripts/verify_installed.py 的 embedding 参考消费者兼容性回归（issue #88）。
#
# 曾回归: dense/原生参考消费者假定本栈"只缺频率缩放反向、前向留在设备上"，带
# scale_grad_by_freq=True 调原生前向。P800 的 XMLIR 构建在任何梯度模式下都拒绝
# 该标志，未注入基线与 context 退出后的原生快照都在第一条失败（#88 使用者验收
# 0/37）。修复: 只对确认受影响的 P800 原生参考前向关闭该标志；CPU 参考反向与
# 注入调用仍用 True。本回归只用 CPU，不依赖设备与 wheel。
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts" / "verify_installed.py"
P800 = {"operator": "embedding", "profile": "p800-kunlunxin-gems5"}
OTHER = {"operator": "embedding", "profile": "ascend910"}
IDS = torch.tensor([[1, 1, 3], [2, 0, 4]])  # 重复索引 1、padding 索引 0
REJECT = ("Check scale_grad_by_freq == false failed, left operand=1, "
          "scale_grad_by_freq = true for embedding is unimplemented.")


@pytest.fixture
def vi(monkeypatch):
    spec = importlib.util.spec_from_file_location("verify_installed_under_test", SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def recorder(monkeypatch):
    """记录每次 F.embedding 调用的 scale_grad_by_freq；可选地模拟拒绝该标志的栈。"""
    real = torch.nn.functional.embedding
    calls, state = [], {"reject": False}

    def fake(input, weight, *args, **kwargs):
        flag = bool(kwargs.get("scale_grad_by_freq", False))
        calls.append(flag)
        if state["reject"] and flag:
            raise RuntimeError(REJECT)
        return real(input, weight, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "embedding", fake)
    return calls, state


def _consumer_weight():
    # 与 verify_installed._consumer 的 tensor() 同式
    values = [math.sin(i * .37 + .19) * .1 for i in range(32 * 16)]
    return torch.tensor(values, dtype=torch.float32).reshape(32, 16)


def _expected_frequency_scaled_grad():
    weight = torch.zeros(32, 16).requires_grad_()
    ref = torch.nn.functional.embedding(IDS, weight, padding_idx=0, scale_grad_by_freq=True)
    return torch.autograd.grad(ref.sum(), weight)[0].detach()


def test_expected_grad_shows_scaling_and_padding():
    """参照本身成立: 索引 1 出现两次仍得 1.0（不是 2.0），padding 行 0 全零。"""
    grad = _expected_frequency_scaled_grad()
    counts = torch.bincount(IDS.flatten(), minlength=32).float()
    present = (counts > 0).float()
    present[0] = 0.0  # padding_idx
    assert torch.equal(grad[:, 0], present)
    assert grad[1, 0].item() == 1.0 and counts[1].item() == 2
    assert torch.count_nonzero(grad[0]) == 0


def test_probe_detects_rejecting_p800_stack(vi, recorder):
    calls, state = recorder
    state["reject"] = True
    weight, ids = _consumer_weight(), IDS
    assert vi._native_embedding_scale_grad_by_freq(torch, P800, weight, ids) is False
    assert calls == [True]


def test_probe_does_not_touch_non_p800_profiles(vi, recorder):
    calls, state = recorder
    state["reject"] = True
    assert vi._native_embedding_scale_grad_by_freq(torch, OTHER, _consumer_weight(), IDS) is True
    assert calls == []


def test_probe_passes_on_healthy_stack(vi, recorder):
    calls, _ = recorder
    assert vi._native_embedding_scale_grad_by_freq(torch, P800, _consumer_weight(), IDS) is True
    assert calls == [True]


def test_probe_reraises_unrelated_errors(vi, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("device failure")
    monkeypatch.setattr(torch.nn.functional, "embedding", boom)
    with pytest.raises(RuntimeError, match="device failure"):
        vi._native_embedding_scale_grad_by_freq(torch, P800, _consumer_weight(), IDS)


def test_baseline_reference_on_affected_stack(vi, monkeypatch, recorder):
    calls, _ = recorder
    monkeypatch.setattr(vi, "_native_embedding_scale_grad_by_freq", lambda torch, entry, weight, ids: False)
    fn = vi._consumer(torch, P800, "cpu", dense_reference=True)
    out, grad = fn()
    out2, grad2 = fn()
    assert calls == [True, False, False]  # CPU 参考用 True；两次原生参考前向都用 False
    assert torch.equal(out, torch.nn.functional.embedding(IDS, _consumer_weight(), padding_idx=0))
    assert torch.equal(grad, _expected_frequency_scaled_grad()) and torch.equal(grad, grad2)
    assert torch.count_nonzero(grad[0]) == 0 and grad[1, 0].item() == 1.0
    assert fn.reference_kind == "dense-reference"


def test_baseline_reference_unchanged_on_healthy_stack(vi, recorder):
    calls, _ = recorder
    fn = vi._consumer(torch, P800, "cpu", dense_reference=True)
    out, grad = fn()
    assert calls == [True, True, True]
    assert torch.equal(grad, _expected_frequency_scaled_grad())
    assert torch.equal(out, torch.nn.functional.embedding(IDS, _consumer_weight(), padding_idx=0))


def test_injected_consumer_keeps_the_flag(vi, monkeypatch, recorder):
    calls, _ = recorder
    monkeypatch.setattr(vi, "_native_embedding_scale_grad_by_freq", lambda torch, entry, weight, ids: False)
    fn = vi._consumer(torch, P800, "cpu", dense_reference=False)
    out, grad = fn()
    assert calls == [True]  # 注入调用仍带该标志，梯度由本机前向的 autograd 给出
    assert torch.equal(out, torch.nn.functional.embedding(IDS, _consumer_weight(), padding_idx=0))
    assert torch.equal(grad, _expected_frequency_scaled_grad())
    assert fn.reference_kind == "native-dispatch"


def test_non_p800_baseline_unchanged_on_healthy_stack(vi, recorder):
    calls, _ = recorder
    fn = vi._consumer(torch, OTHER, "cpu", dense_reference=True)
    out, grad = fn()
    assert calls == [True, True]  # CPU 参考一次；非 P800 不探测，原生前向照旧带该标志
    assert torch.equal(grad, _expected_frequency_scaled_grad())
