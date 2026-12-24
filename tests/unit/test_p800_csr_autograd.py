# P800 CSR 构造 autograd 伴生的 CPU 回归（issue #88）。
#
# 背景: XMLIR 1.0.0.1 的 aten::sparse_mask 需要 bool index_add_，而厂商没有实现，
# torch.sparse_csr_tensor(crow, col, values) 的 values 叶子因此无法求梯度，候选的 CSR SpMM
# 反向在把 CSR 梯度交回 values 叶子时失败。伴生在注册 P800 的 spmm 入口时替换两个构造
# 重载的 Autograd 核：前向照旧 redispatch 到厂商 kernel，反向不经过 sparse_mask。
#
# 本文件只用 CPU：把伴生的分发键指向 CPU 后端，对照 torch 自带的 sparse_mask 公式。
# torch.library 不允许第二个 Library 对象重复注册同一个 (算子, 键)，所以真实的 CPU 注册
# 每个测试进程只做一次（模块级夹具）；ensure_installed 的判定逻辑用记录式的假 Library 测。
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import flagos_op.p800_csr_autograd as compat

CROW = [0, 2, 3, 4]
COL = [0, 2, 1, 2]
SIZE = (3, 3)
_CPU_LIBRARY = []


def stock_values_gradient(grad, crow, col, size, layout=torch.sparse_csr):
    """torch 自带的公式: sparse_mask(grad.to_dense(), self).values()（CPU 上可用）。"""
    pattern = torch.sparse_compressed_tensor(
        crow, col, torch.ones(col.numel(), dtype=torch.bool), size, layout=layout)
    return torch.ops.aten.sparse_mask(grad.to_dense(), pattern).values()


@pytest.fixture(scope="module")
def cpu_registered():
    """Register the two companion kernels on AutogradCPU once for this process."""
    if not _CPU_LIBRARY:
        compat._FUNCTIONS.clear()
        library = torch.library.Library("aten", "IMPL")
        for name, with_size in compat.OPS.items():
            library.impl(name, compat.KERNELS[with_size], "AutogradCPU")
        _CPU_LIBRARY.append(library)
    return _CPU_LIBRARY[0]


@pytest.fixture
def fresh(monkeypatch):
    """Reset the process record; the real registration state is left alone."""
    monkeypatch.setattr(compat, "_LIBRARY", None)
    monkeypatch.setattr(compat, "_RECORD", {"state": "not_requested", "reason": None, "xmlir": None,
                                            "probe": None, "probe_after_install": None, "operators": []})
    return compat


# ---------------------------------------------------------------- pure decisions

@pytest.mark.parametrize("stack, xmlir, reason", [
    (False, "1.0.0.1", "not a torch_xmlir stack"),
    (True, None, "xmlir None is not in the known-affected set ['1.0.0.1']"),
    (True, "1.0.0.2", "xmlir '1.0.0.2' is not in the known-affected set ['1.0.0.1']"),
    (True, "1.0.0.1", None),
])
def test_gate_reason(stack, xmlir, reason):
    assert compat.gate_reason(stack=stack, xmlir=xmlir) == reason


@pytest.mark.parametrize("stock_ok, expected", [
    (True, ("not_needed", "the stock CSR constructor backward works")),
    (None, ("failed", "the capability probe raised an unknown error")),
    (False, ("install", "the stock CSR constructor backward fails")),
])
def test_probe_verdict(stock_ok, expected):
    assert compat.probe_verdict(stock_ok) == expected


# ---------------------------------------------------------------- gradient math

def _csr(crow, col, values, size=SIZE):
    return torch.sparse_csr_tensor(torch.tensor(crow), torch.tensor(col), values, size=size)


def test_same_pattern_gradient_is_just_the_values():
    crow, col = torch.tensor(CROW), torch.tensor(COL)
    grad = _csr(CROW, COL, torch.arange(4, dtype=torch.float32))
    out = compat.values_gradient(grad, crow, col, torch.sparse_csr, SIZE)
    assert torch.equal(out, grad.values()) and out.shape == (4,)


def test_csr_gradient_with_another_pattern_matches_the_stock_formula():
    crow, col = torch.tensor(CROW), torch.tensor(COL)
    # the gradient carries one extra entry (2, 0)
    grad = _csr([0, 3, 4, 5], [0, 1, 2, 2, 0], torch.arange(5, dtype=torch.float32))
    got = compat.values_gradient(grad, crow, col, torch.sparse_csr, SIZE)
    assert torch.equal(got, stock_values_gradient(grad, crow, col, SIZE))


def test_dense_gradient_matches_the_stock_formula():
    crow, col = torch.tensor(CROW), torch.tensor(COL)
    dense = torch.arange(9, dtype=torch.float32).reshape(3, 3)        # entries (0,0) (0,2) (1,1) (2,2)
    got = compat.values_gradient(dense, crow, col, torch.sparse_csr, SIZE)
    assert got.tolist() == [0.0, 2.0, 4.0, 8.0]
    assert torch.equal(got, stock_values_gradient(dense, crow, col, SIZE))


def test_int32_row_pointers_are_accepted():
    crow32, col64 = torch.tensor(CROW, dtype=torch.int32), torch.tensor(COL)
    grad = _csr(CROW, COL, torch.arange(4, dtype=torch.float32))
    assert torch.equal(compat.values_gradient(grad, crow32, col64, torch.sparse_csr, SIZE),
                       torch.arange(4, dtype=torch.float32))


def test_csc_gradient_matches_the_stock_formula():
    cc, cp = torch.tensor(CROW), torch.tensor(COL)          # column pointers / row indices
    values = torch.arange(4, dtype=torch.float32)
    grad = torch.sparse_csc_tensor(torch.tensor([0, 3, 4, 5]), torch.tensor([0, 1, 2, 2, 0]),
                                   torch.arange(5, dtype=torch.float32), size=SIZE)
    got = compat.values_gradient(grad, cc, cp, torch.sparse_csc, SIZE)
    assert torch.equal(got, stock_values_gradient(grad, cc, cp, SIZE, layout=torch.sparse_csc))
    same = torch.sparse_csc_tensor(cc, cp, values, size=SIZE)
    assert torch.equal(compat.values_gradient(same, cc, cp, torch.sparse_csc, SIZE), same.values())


def test_empty_pattern_gives_an_empty_gradient():
    crow, col = torch.tensor([0, 0]), torch.tensor([], dtype=torch.int64)
    grad = _csr([0, 0], [], torch.zeros(0), size=(1, 3))
    assert compat.values_gradient(grad, crow, col, torch.sparse_csr, (1, 3)).numel() == 0
    assert compat.values_gradient(torch.zeros(3, 3), crow, col, torch.sparse_csr, (1, 3)).numel() == 0


def test_block_layouts_fall_back_to_the_stock_formula():
    crow, col = torch.tensor([0, 1, 1]), torch.tensor([0])
    grad = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    got = compat.values_gradient(grad, crow, col, torch.sparse_bsr, (4, 2), block_shape=(2, 2))
    pattern = torch.sparse_compressed_tensor(crow, col, torch.ones(1, 2, 2, dtype=torch.bool),
                                             (4, 2), layout=torch.sparse_bsr)
    assert torch.equal(got, torch.ops.aten.sparse_mask(grad, pattern).values())


def test_block_layout_without_size_is_rejected():
    crow, col = torch.tensor([0, 1, 1]), torch.tensor([0])
    with pytest.raises(NotImplementedError, match="explicit size"):
        compat.values_gradient(torch.zeros(4, 2), crow, col, torch.sparse_bsr, None, block_shape=(2, 2))


# ---------------------------------------------------------------- end to end on CPU

def test_both_constructors_keep_the_forward_and_give_the_values_a_gradient(cpu_registered):
    crow, col = torch.tensor(CROW), torch.tensor(COL)
    values = torch.tensor([.2, -.3, .4, .5], requires_grad=True)
    for built in (torch.sparse_csr_tensor(crow, col, values, size=SIZE),      # explicit size
                  torch.sparse_csr_tensor(crow, col, values)):                # inferred size
        assert built.layout == torch.sparse_csr and tuple(built.shape) == SIZE
        assert torch.equal(built.values().detach(), values.detach())
        assert torch.equal(built.crow_indices(), crow) and torch.equal(built.col_indices(), col)
        assert built.values().dtype == values.dtype
        assert type(built.grad_fn).__name__.startswith("SparseCompressedTensorAutograd")
        (grad,) = torch.autograd.grad(built.values().square().sum(), (values,))
        assert torch.equal(grad, 2 * values.detach())


def test_construction_without_grad_has_no_node(cpu_registered):
    crow, col = torch.tensor(CROW), torch.tensor(COL)
    values = torch.tensor([.2, -.3, .4, .5], requires_grad=True)
    with torch.no_grad():
        built = torch.sparse_csr_tensor(crow, col, values, size=SIZE)
    assert built.grad_fn is None and not built.requires_grad
    detached = torch.sparse_csr_tensor(crow, col, values.detach(), size=SIZE)
    assert detached.grad_fn is None


def test_training_step_matches_the_dense_reference(cpu_registered):
    crow, col = torch.tensor(CROW), torch.tensor(COL)
    rhs = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]], requires_grad=True)
    values = torch.tensor([.2, -.3, .4, .5], requires_grad=True)
    out = torch.sparse.mm(torch.sparse_csr_tensor(crow, col, values, size=SIZE), rhs)
    values_grad, rhs_grad = torch.autograd.grad(out.square().sum(), (values, rhs))
    dense = torch.zeros(3, 3).index_put((torch.tensor([0, 0, 1, 2]), col), values)
    dense_out = dense @ rhs
    dense_values_grad, dense_rhs_grad = torch.autograd.grad(dense_out.square().sum(), (values, rhs))
    assert torch.allclose(out.to_dense(), dense_out, atol=1e-6)
    assert torch.allclose(values_grad, dense_values_grad, atol=1e-6)
    assert torch.allclose(rhs_grad, dense_rhs_grad, atol=1e-5)


# ---------------------------------------------------------------- installation logic

class _FakeLibrary:
    created = []

    def __init__(self, namespace, kind):
        assert (namespace, kind) == ("aten", "IMPL")
        self.impls = []
        _FakeLibrary.created.append(self)

    def impl(self, name, fn, key=""):
        self.impls.append((name, fn.__name__, key))


@pytest.fixture
def fake_library(monkeypatch):
    _FakeLibrary.created.clear()
    monkeypatch.setattr(torch.library, "Library", _FakeLibrary)
    return _FakeLibrary


def test_not_installed_outside_an_xmlir_stack(fresh, fake_library, monkeypatch):
    monkeypatch.setattr(compat.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(compat, "_xmlir_version", lambda: "1.0.0.1")
    monkeypatch.setattr(compat, "_run_probe", lambda torch: pytest.fail("the probe must not run"))
    record = fresh.ensure_installed()
    assert record["state"] == "gated" and record["reason"] == "not a torch_xmlir stack"
    assert record["installed"] is False and record["operators"] == []
    assert fresh.status()["installed"] is False and _FakeLibrary.created == []


def test_gated_by_xmlir_version_without_running_the_probe(fresh, fake_library, monkeypatch):
    monkeypatch.setattr(compat.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(compat, "_xmlir_version", lambda: "1.0.0.2")
    monkeypatch.setattr(compat, "_run_probe", lambda torch: pytest.fail("the probe must not run"))
    record = fresh.ensure_installed()
    assert record["state"] == "gated" and record["reason"].startswith("xmlir '1.0.0.2'")
    assert record["probe"] is None and _FakeLibrary.created == []


def _simulate(monkeypatch, *, xmlir, probes):
    monkeypatch.setattr(compat.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(compat, "_xmlir_version", lambda: xmlir)
    monkeypatch.setattr(compat, "_run_probe", lambda torch: probes.pop(0))


def test_installed_when_the_stock_backward_fails(fresh, fake_library, monkeypatch):
    probes = [(False, "the stock backward fails: RuntimeError: [NOT IMPLEMENTED]"),
              (True, "the stock backward works")]
    _simulate(monkeypatch, xmlir="1.0.0.1", probes=probes)
    record = fresh.ensure_installed()
    assert record["state"] == "installed" and record["installed"] is True
    assert record["xmlir"] == "1.0.0.1" and record["probe"].startswith("the stock backward fails")
    assert record["probe_after_install"] == "the stock backward works"
    assert sorted(record["operators"]) == sorted(compat.OPS)
    assert [(name, key) for name, _, key in _FakeLibrary.created[0].impls] == [
        (name, compat._DISPATCH_KEY) for name in compat.OPS]
    assert probes == []
    # idempotent: the second call neither probes nor registers again
    again = fresh.ensure_installed()
    assert again["state"] == "installed" and again["installed"] is True
    assert len(_FakeLibrary.created) == 1 and probes == []


def test_not_needed_when_the_stock_backward_works(fresh, fake_library, monkeypatch):
    probes = [(True, "the stock backward works")]
    _simulate(monkeypatch, xmlir="1.0.0.1", probes=probes)
    record = fresh.ensure_installed()
    assert record["state"] == "not_needed" and record["installed"] is False
    assert record["operators"] == [] and _FakeLibrary.created == []


def test_not_installed_when_the_probe_raises_something_else(fresh, fake_library, monkeypatch):
    probes = [(None, "the probe raised AcceleratorError: device failure")]
    _simulate(monkeypatch, xmlir="1.0.0.1", probes=probes)
    record = fresh.ensure_installed()
    assert record["state"] == "failed" and record["installed"] is False
    assert record["reason"] == "the capability probe raised an unknown error"
    assert record["probe"].startswith("the probe raised") and _FakeLibrary.created == []


def test_reported_when_the_probe_still_fails_after_installation(fresh, fake_library, monkeypatch):
    probes = [(False, "the stock backward fails"), (False, "the stock backward fails")]
    _simulate(monkeypatch, xmlir="1.0.0.1", probes=probes)
    record = fresh.ensure_installed()
    assert record["state"] == "failed" and record["installed"] is True
    assert record["reason"].startswith("installed, but the capability probe still does not pass")


def test_registration_errors_are_reported(fresh, fake_library, monkeypatch):
    probes = [(False, "the stock backward fails")]
    _simulate(monkeypatch, xmlir="1.0.0.1", probes=probes)

    def refusing(self, name, fn, key=""):
        raise RuntimeError("already registered")
    monkeypatch.setattr(_FakeLibrary, "impl", refusing)
    record = fresh.ensure_installed()
    assert record["state"] == "failed" and record["installed"] is False
    assert record["reason"] == "registration failed: RuntimeError: already registered"


def test_run_probe_classifies_the_known_failure(monkeypatch):
    class AcceleratorError(RuntimeError):
        pass
    calls = []

    def fake_probe(torch, device):
        calls.append(device)
        raise AcceleratorError("[NOT IMPLEMENTED]: error code= 4(.../index_add.cpp:214)")
    monkeypatch.setattr(compat, "probe", fake_probe)
    stock_ok, note = compat._run_probe(sys.modules["torch"])
    assert stock_ok is False and note.startswith("the stock backward fails") and "NOT IMPLEMENTED" in note
    assert calls == ["cuda"]

    def other(torch, device):
        raise AcceleratorError("device failure")
    monkeypatch.setattr(compat, "probe", other)
    assert compat._run_probe(sys.modules["torch"])[0] is None

    def works(torch, device):
        return True
    monkeypatch.setattr(compat, "probe", works)
    assert compat._run_probe(sys.modules["torch"]) == (True, "the stock backward works")


def test_known_failure_signatures():
    assert compat._known_failure(RuntimeError("[NOT IMPLEMENTED]: error code= 4"))
    assert not compat._known_failure(RuntimeError("device failure"))
    assert not compat._known_failure(ValueError("[NOT IMPLEMENTED]"))


def test_stock_backward_works_on_cpu():
    # the probe itself is exercised on the only backend this file has
    assert compat.probe(torch, "cpu") is True


def test_importing_the_module_does_not_import_torch():
    # the candidate's startup hook must be able to load the package without torch
    src = Path(__file__).resolve().parents[2] / "src"
    code = ("import sys; sys.path.insert(0, sys.argv[1]);\n"
            "import flagos_op.p800_csr_autograd as c; print('torch' in sys.modules, sorted(c.OPS))")
    out = subprocess.run([sys.executable, "-I", "-S", "-c", code, str(src)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False ['sparse_compressed_tensor.comp_plain_value', 'sparse_compressed_tensor.comp_plain_value_size']"
