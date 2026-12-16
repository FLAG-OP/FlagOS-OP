"""CPU dispatcher checks for the expanded installation adapters."""
import importlib
import sys
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("gqa", [False, True])
@pytest.mark.parametrize("mask_kind", ["none", "float", "bool", "causal"])
def test_sdpa_adapter_real_dispatcher_gradients(monkeypatch, gqa, mask_kind):
    from flagos_op import adapters
    from ops.sdpa.kernel import autograd

    torch.set_num_threads(1)
    def mathematical(q, k, v, mask=None, dropout=0., causal=False,
                     scale=None, enable_gqa=False):
        if enable_gqa:
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
            v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
        scores = q @ k.transpose(-1, -2) * (scale if scale is not None else q.shape[-1] ** -.5)
        if causal:
            scores = scores.masked_fill(~torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).tril(), -float("inf"))
        if mask is not None:
            scores = scores.masked_fill(~mask, -float("inf")) if mask.dtype == torch.bool else scores + mask
        return torch.softmax(scores, -1) @ v

    monkeypatch.setattr(adapters, "import_module", lambda *a: SimpleNamespace(sdpa_triton=mathematical))
    monkeypatch.setitem(sys.modules, "flagos_op.ops.sdpa.kernel.autograd", autograd)
    fn = adapters.make({"operator": "sdpa", "backend": "triton_level"})
    q = torch.linspace(-.4, .7, 24).reshape(1, 2, 3, 4).requires_grad_()
    heads = 1 if gqa else 2
    k = torch.linspace(-.3, .9, heads * 20).reshape(1, heads, 5, 4).requires_grad_()
    v = torch.linspace(.8, -.5, heads * 20).reshape_as(k).requires_grad_()
    mask = None
    if mask_kind == "float":
        mask = torch.tensor([[.1, -.3, .2, .0, .3]], requires_grad=True)
    elif mask_kind == "bool":
        mask = torch.tensor([[True, False, True, True, False]])
    causal = mask_kind == "causal"
    inputs = [q, k, v] + ([mask] if mask_kind == "float" else [])
    native = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask, is_causal=causal, enable_gqa=gqa, scale=.4)
    gradients = torch.autograd.grad(native.square().sum(), inputs)
    hits = []
    def counted(*a, **kw):
        hits.append(1)
        return fn(*a, **kw)
    lib = torch.library.Library("aten", "IMPL")
    try:
        lib.impl("scaled_dot_product_attention", counted, "CPU")
        lib.impl("scaled_dot_product_attention", counted, "AutogradCPU")
        actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask, is_causal=causal, enable_gqa=gqa, scale=.4)
        actual_grad = torch.autograd.grad(actual.square().sum(), inputs)
        torch.testing.assert_close(actual, native, atol=2e-6, rtol=2e-5)
        for a, b in zip(actual_grad, gradients):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        for context in (torch.no_grad(), torch.inference_mode()):
            with context:
                torch.testing.assert_close(torch.nn.functional.scaled_dot_product_attention(q, k, v, mask, is_causal=causal, enable_gqa=gqa, scale=.4), native, atol=2e-6, rtol=2e-5)
        assert len(hits) == 3
    finally:
        lib._destroy()


def test_sdpa_training_dropout_rejected_before_kernel():
    from ops.sdpa.kernel.autograd import apply
    q = torch.ones(1, 1, 2, 2, requires_grad=True)
    def forbidden(*a, **kw):
        pytest.fail("unsupported backward must fail before invoking a kernel")
    with pytest.raises(NotImplementedError, match="dropout_p=0"):
        apply(forbidden, q, q, q, dropout_p=.1)


def test_installed_ascend_kernels_import_private_common(tmp_path):
    root = Path(__file__).resolve().parents[2]
    package = tmp_path / "flagos_op"
    for rel in ["", "common", "ops"]:
        (package / rel).mkdir(parents=True, exist_ok=True)
        (package / rel / "__init__.py").touch()
    shutil.copy2(root / "common/ascend_dense.py", package / "common/ascend_dense.py")
    names = ("linear", "layer_norm", "native_layer_norm", "matmul", "softmax", "_softmax", "gelu")
    for name in names:
        for rel in [f"ops/{name}", f"ops/{name}/kernel"]:
            (package / rel).mkdir()
            (package / rel / "__init__.py").touch()
        shutil.copy2(root / f"ops/{name}/kernel/ascend910.py", package / f"ops/{name}/kernel/ascend910.py")
    code = f"""
import sys, importlib
sys.path.insert(0, {str(tmp_path)!r})
for name in {names!r}:
    module = importlib.import_module('flagos_op.ops.' + name + '.kernel.ascend910')
    assert module.PLATFORM == 'ascend910'
    assert module.has_ascend_stack.__module__ == 'flagos_op.common.ascend_dense'
assert 'common' not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stdout + proc.stderr
