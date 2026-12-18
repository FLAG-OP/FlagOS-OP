"""CPU semantic and real dispatcher checks for foundation packaging adapters."""
import importlib
import sys

import pytest

torch = pytest.importorskip("torch")


def adapter(monkeypatch, op):
    from flagos_op import foundation
    kernel = importlib.import_module(f"ops.{op}.kernel.torch_level")
    monkeypatch.setattr(foundation, "import_module", lambda *a: kernel)
    return foundation.make({"operator": op, "backend": "torch_level", "schema": op})


@pytest.mark.parametrize("op", ["type_as", "clone", "contiguous"])
def test_real_autograd_dispatcher(monkeypatch, op):
    fn = adapter(monkeypatch, op)
    x = torch.arange(12., dtype=torch.float64).reshape(3, 4).T.requires_grad_()
    args = (x, torch.empty((), dtype=torch.float32)) if op == "type_as" else (x,)
    expected = getattr(torch.ops.aten, op)(*args)
    expected_grad = torch.autograd.grad(expected.square().sum(), x)[0]
    hits = []
    def counted(*a, **kw):
        hits.append(1)
        return fn(*a, **kw)
    lib = torch.library.Library("aten", "IMPL")
    try:
        lib.impl(op, counted, "AutogradCPU")
        out = getattr(torch.ops.aten, op)(*args)
        grad = torch.autograd.grad(out.square().sum(), x)[0]
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(grad, expected_grad)
        assert len(hits) == 1
        assert out is not x
        for context in (torch.no_grad(), torch.inference_mode()):
            with context:
                torch.testing.assert_close(getattr(torch.ops.aten, op)(*args), expected)
    finally:
        lib._destroy()


def test_alias_contracts(monkeypatch):
    x = torch.ones(2, requires_grad=True)
    y = adapter(monkeypatch, "detach")(x)
    assert y.data_ptr() == x.data_ptr() and not y.requires_grad and y is not x
    assert adapter(monkeypatch, "contiguous")(x) is x
    assert adapter(monkeypatch, "type_as")(x, x) is x
    y[0] = 5
    assert x[0] == 5


@pytest.mark.parametrize("shape,stride", [((), ()), ((0, 2), (8, 2)), ((2, 3), (5, 1)), ((2, 3), (0, 1))])
def test_allocation_layout(monkeypatch, shape, stride):
    fn = adapter(monkeypatch, "empty_strided")
    out = fn(shape, stride, dtype=torch.float64)
    expected = torch.empty_strided(shape, stride, dtype=torch.float64)
    assert out.shape == expected.shape and out.stride() == expected.stride()
    assert out.dtype == expected.dtype and out.device == expected.device
    out.fill_(7)
    assert bool((out == 7).all())


@pytest.mark.parametrize("shape,stride", [((2,), (1, 1)), ((-1,), (1,)), ((2,), (-1,))])
def test_invalid_layout(monkeypatch, shape, stride):
    with pytest.raises(RuntimeError):
        adapter(monkeypatch, "empty_strided")(shape, stride)


@pytest.mark.parametrize("op", ["item", "_local_scalar_dense"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.bool])
def test_scalar_source_semantics(monkeypatch, op, dtype):
    fn = adapter(monkeypatch, op)
    value = torch.tensor(1, dtype=dtype)
    out = fn(value)
    assert type(out) is type(value.item()) and out == value.item()
    with pytest.raises(RuntimeError):
        fn(torch.ones(2))


@pytest.mark.parametrize("op", ["empty", "result_type", "detach_", "copy_", "dropout"])
def test_unsafe_candidates_rejected(op):
    from flagos_op.foundation import make
    with pytest.raises(ValueError, match="Unsafe foundation candidate"):
        make({"operator": op, "backend": "torch_level"})


@pytest.mark.parametrize("which", ["slice", "transpose", "channels_last", "scalar", "empty"])
@pytest.mark.parametrize("fmt", [None, torch.contiguous_format, torch.preserve_format])
def test_empty_like_compacts_and_preserves_layout(monkeypatch, which, fmt):
    values = {
        "slice": torch.arange(24.).reshape(4, 6)[:, ::2],
        "transpose": torch.arange(24.).reshape(4, 6).T,
        "channels_last": torch.ones(2, 3, 4, 5).to(memory_format=torch.channels_last),
        "scalar": torch.tensor(1.), "empty": torch.empty(0, 2),
    }
    view = values[which]
    actual = adapter(monkeypatch, "empty_like")(view, memory_format=fmt)
    expected = torch.empty_like(view, memory_format=fmt)
    assert actual.shape == expected.shape and actual.stride() == expected.stride()


def test_requires_torch_composition(monkeypatch):
    from flagos_op.foundation import make
    with pytest.raises(ValueError, match="Unsupported foundation candidate"):
        make({"operator": "clone", "backend": "triton_level"})


def test_combined_allocation_dispatcher_is_acyclic(monkeypatch):
    like = adapter(monkeypatch, "empty_like")
    strided = adapter(monkeypatch, "empty_strided")
    detached = adapter(monkeypatch, "detach")
    x = torch.arange(12.).reshape(3, 4).T
    lib = torch.library.Library("aten", "IMPL")
    try:
        for key in ("CPU", "AutogradCPU"):
            lib.impl("empty_like", like, key)
            lib.impl("empty_strided", strided, key)
            lib.impl("detach", detached, key)
        for context in (torch.enable_grad(), torch.no_grad(), torch.inference_mode()):
            with context:
                y = torch.empty_like(x)
                assert y.stride() == x.stride()
                z = torch.empty_strided((0, 3), (8, 2))
                assert z.stride() == (8, 2)
                out = torch.ops.aten.detach(x)
                assert out.data_ptr() == x.data_ptr() and not out.requires_grad
    finally:
        lib._destroy()
