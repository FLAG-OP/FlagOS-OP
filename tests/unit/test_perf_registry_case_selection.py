# 复审 #78 门禁轮回归（CPU-only，不触设备）：
# 1) 同进程连续 load_cases 两次，本批 21 条 case ID 稳定；并以"替身
#    facade"核对 linear/SpMM 各自选中本算子后端（无跨算子 kernel 串味）
# 2) gelu perf 用例平台白名单：thead/ascend 各选自己后端，p800 为空
# 3) spmm fp64 reference 仅 NPU profile 回退 CPU
import sys

import pytest

from common.device import load_profile
from common.perf_registry import load_cases

OPS = ("linear", "matmul", "layer_norm", "native_layer_norm",
       "softmax", "_softmax", "gelu", "spmm")

_TARGET_IDS = [
    "ops.linear.native", "ops.linear.torch", "ops.linear.reference",
    "ops.matmul.native", "ops.matmul.reference",
    "ops.layer_norm.native", "ops.layer_norm.torch",
    "ops.layer_norm.reference",
    "ops.native_layer_norm.native", "ops.native_layer_norm.torch",
    "ops.native_layer_norm.reference",
    "ops.softmax.native", "ops.softmax.reference",
    "ops._softmax.native", "ops._softmax.reference",
    "ops.gelu.triton", "ops.gelu.native", "ops.gelu.torch",
    "ops.gelu.reference",
    "ops.spmm.index_add", "ops.spmm.reference",
]


class _FakeBackend:
    def __init__(self, tag):
        self.tag = tag


class _FakePlatform:
    """替身 facade：记录 (backend_tag, neutral_name) 选中关系。"""

    def __init__(self, tag):
        self.tag = tag
        self.selected = []

    def get_backend(self, profile_name):
        return _FakeBackend(self.tag)

    def backend_fn(self, backend, name):
        self.selected.append((backend.tag, name))
        return lambda *a, **k: (backend.tag, name)


def _patch_providers(monkeypatch):
    """给 registry 缓存实例注入替身 _load_platform（键=算子 tag）。"""
    import common.perf_registry as R

    orig_load = R._load
    originals = {}
    tags = {op: op for op in OPS}

    def fake_load(pid, path):
        mod = orig_load(pid, path)  # 真实缓存实例（避免递归）
        op = next(op for op in OPS if pid == f"ops.{op}")
        fake = _FakePlatform(tags[op])
        monkeypatch.setattr(mod, "_load_platform", lambda: fake,
                            raising=False)
        originals[pid] = fake
        return mod

    monkeypatch.setattr(R, "_load", fake_load)
    return originals


def test_load_cases_twice_returns_stable_21(monkeypatch):
    prof = load_profile("ascend910")
    first = [c for c in load_cases(prof, pattern="ops.")
             if c.case_id in _TARGET_IDS]
    assert [c.case_id for c in first] == _TARGET_IDS
    second = [c for c in load_cases(prof, pattern="ops.")
              if c.case_id in _TARGET_IDS]
    assert [c.case_id for c in second] == _TARGET_IDS


def test_native_binding_follows_provider(monkeypatch):
    from dataclasses import replace

    prof = load_profile("ascend910")
    fakes = _patch_providers(monkeypatch)
    cases = {c.case_id: c for c in load_cases(prof, pattern="ops.")
             if c.case_id in _TARGET_IDS}
    # 后端归属以 ascend910 profile 完成选择；make_fn 的输入构造改用
    # CPU 配置（替身 fn 不触设备，CPU runner 可复现），归属断言不变
    cpu_inputs = replace(prof, torch_device="cpu")
    fn = cases["ops.linear.native"].make_fn(cpu_inputs)
    assert fn() == ("linear", "linear")
    fn_spmm = cases["ops.spmm.index_add"].make_fn(cpu_inputs)
    assert fn_spmm() == ("spmm", "spmm")
    assert fakes["ops.linear"].selected == [("linear", "linear")]
    assert fakes["ops.spmm"].selected == [("spmm", "spmm")]


def test_gelu_platform_selection(monkeypatch):
    # 经替身核对平台选择：thead → triton_level/thead_ppu；ascend →
    # ascend910 backend；p800 → 空列表（不回落 thead）
    import common.perf_registry as R

    calls = []
    orig_load = R._load

    def fake_load(pid, path):
        mod = orig_load(pid, path)
        if pid != "ops.gelu":
            return mod

        def fake_load_by_path(rel, entry):
            calls.append((rel, entry))
            return lambda *a, **k: entry

        def fake_platform():
            class _Backend:
                gelu_triton = lambda *a, **k: "ascend_triton"  # noqa: E731
                gelu_native = lambda *a, **k: "ascend_native"  # noqa: E731

            class _P:
                def get_backend(self, name):
                    calls.append(("ascend_backend", name))
                    return _Backend()

            return _P()

        monkeypatch.setattr(mod, "_load_by_path", fake_load_by_path,
                            raising=False)
        monkeypatch.setattr(mod, "_load_platform", fake_platform,
                            raising=False)
        return mod

    monkeypatch.setattr(R, "_load", fake_load)

    thead = [c.case_id for c in load_cases(load_profile("thead-ppu"),
                                           pattern="ops.gelu.")
             if c.case_id.startswith("ops.gelu.")]
    assert "ops.gelu.triton" in thead and "ops.gelu.native" in thead
    assert ("kernel/triton_level.py", "gelu_triton") in calls
    assert ("kernel/thead_ppu.py", "gelu_ppu") in calls

    calls.clear()
    ascend = [c.case_id for c in load_cases(load_profile("ascend910"),
                                            pattern="ops.gelu.")
              if c.case_id.startswith("ops.gelu.")]
    assert "ops.gelu.triton" in ascend and "ops.gelu.native" in ascend
    assert ("ascend_backend", "ascend910") in calls
    assert not any(rel.startswith("kernel/triton_level")
                   for rel, _ in calls)

    p800 = [c.case_id for c in load_cases(load_profile("p800-kunlunxin"),
                                          pattern="ops.gelu.")
            if c.case_id.startswith("ops.gelu.")]
    assert p800 == [], "p800 不得选到 thead/ascend 的 gelu perf 用例"


def test_efficient_attention_perf_platform_scope():
    # 复审 #81 二轮第 3 点: perf 用例仅 ascend910 入选，
    # CPU/thead/p800 显式排除
    cases = [c.case_id for c in load_cases(load_profile("ascend910"),
                                           pattern="ops.efficient_attention")]
    assert "ops.efficient_attention.a1" in cases
    for name in ("cpu", "thead-ppu", "p800-kunlunxin"):
        cases = [c.case_id for c in load_cases(load_profile(name),
                                               pattern="ops.efficient_attention")]
        assert "ops.efficient_attention.a1" not in cases, (
            f"profile {name} 不得选到 ascend 专属 perf 用例")


def test_probe_a1_gate_cpu(monkeypatch):
    # 复审 #81 三轮表 3: gate 共享判定的 CPU 正/负例
    # （失败 / 缺例 / 错误 dtype / 错误 K 长度 → 各自指出具体用例）
    from probes.ascend910_attention_probe import gate_a1_registered

    def _mk(returns6=True, dtype_philox="torch.int64", mq=(64, 64)):
        out_m = {"shape": [2, 64, 4, 32], "dtype": "torch.float16"}
        lse_m = {"shape": [2, 4, 64], "dtype": "torch.float32"}
        phil = {"shape": [], "dtype": dtype_philox}
        cases = {}
        for name in ("base_fp16", "base_bf16", "base_fp32", "causal_fp16"):
            cases[name] = {"ok": True, "n_returns": 6 if returns6 else 5,
                           "returns": [out_m, lse_m, phil, dict(phil),
                                       {"v": mq[0]}, {"v": mq[1]}],
                           "out_dtype": "torch.float16",
                           "lse_dtype": "torch.float32",
                           "max_seqlen": list(mq),
                           "out_vs_ref": {"rel": 1e-4},
                           "lse_rel": 1e-7, "lse_rel_all": [1e-7],
                           "out_rel_all": [1e-4]}
        return {"cases": cases, "all_pass": True}

    rc, bad = gate_a1_registered(_mk())
    assert rc == 0 and bad == []
    # 注入失败
    r = _mk(); r["cases"]["base_fp16"]["ok"] = False; r["all_pass"] = False
    rc, bad = gate_a1_registered(r)
    assert rc == 1 and bad == ["base_fp16"]
    # 缺例
    r = _mk(); r["cases"].pop("causal_fp16")
    rc, bad = gate_a1_registered(r)
    assert rc == 1 and bad == ["causal_fp16"]
    # 错误 philox dtype
    r = _mk(dtype_philox="torch.int32"); r["all_pass"] = False
    for c in r["cases"].values(): c["ok"] = False
    rc, bad = gate_a1_registered(r)
    assert rc == 1 and "base_fp16" in bad
    # 错误 K 长度（max_seqlen=[1,1] 与 out/lse 实际 64 不一致）
    r = _mk(mq=(1, 1)); r["all_pass"] = False
    for c in r["cases"].values(): c["ok"] = False
    rc, bad = gate_a1_registered(r)
    assert rc == 1 and "base_fp16" in bad


def test_spmm_reference_device_policy():
    from ops.spmm.example import _ref_device

    class _P:
        pass

    p_npu = _P(); p_npu.name = "ascend910"; p_npu.torch_device = "npu:0"
    p_p800 = _P(); p_p800.name = "p800-kunlunxin"; p_p800.torch_device = "cuda:1"
    p_head = _P(); p_head.name = "thead-ppu"; p_head.torch_device = "cuda:6"
    assert _ref_device(p_npu) == "cpu"
    assert _ref_device(p_p800) == "cuda:1"
    assert _ref_device(p_head) == "cuda:6"
