"""Real CPU dispatcher contracts for shared source and wheel autograd helpers."""
import importlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def embedding_backend():
    # CPU semantic backend uses native backward, like the production facades.
    # Forward deliberately uses gather, whose automatic gradient is insufficient.
    def embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
        return weight.index_select(0, indices.reshape(-1)).reshape(*indices.shape, weight.shape[1])
    def backward(grad, indices, rows, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
        if sparse:
            raise NotImplementedError("dense backward only")
        return torch.ops.aten.embedding_dense_backward(grad, indices, rows, padding_idx, scale_grad_by_freq)
    return SimpleNamespace(embedding=embedding, embedding_backward=backward)


def adapter(monkeypatch, operator, backend):
    from flagos_op import adapters
    shared = importlib.import_module(f"ops.{operator}.kernel.autograd")
    monkeypatch.setitem(sys.modules, f"flagos_op.ops.{operator}.kernel.autograd", shared)
    monkeypatch.setattr(adapters, "import_module", lambda *args: backend)
    name = backend.__name__.split(".")[-1] if operator == "sdpa_math" else "cpu_fixture"
    return adapters.make({"operator": operator, "backend": name})


@pytest.mark.parametrize("padding,scale", [(-1, False), (0, False), (-1, True), (0, True)])
@pytest.mark.parametrize("shape", [(4,), (2, 2)])
def test_embedding_cpu_dispatcher_semantic_gradients(monkeypatch, embedding_backend, padding, scale, shape):
    torch.set_num_threads(1)
    ids = torch.tensor([0, 1, 1, 2]).reshape(shape)
    weight = torch.linspace(-.4, .5, 15, dtype=torch.float64).reshape(5, 3).requires_grad_()
    native = torch.ops.aten.embedding(weight, ids, padding, scale)
    derivative = torch.linspace(.1, .8, native.numel(), dtype=torch.float64).reshape(native.shape)
    reference = torch.autograd.grad((native * derivative).sum(), weight)[0]
    fn = adapter(monkeypatch, "embedding", embedding_backend)
    hits = []
    def counted(*args, **kw):
        hits.append(1)
        return fn(*args, **kw)
    lib = torch.library.Library("aten", "IMPL")
    try:
        lib.impl("embedding", counted, "CPU")
        lib.impl("embedding", counted, "AutogradCPU")
        actual = torch.ops.aten.embedding(weight, ids, padding, scale)
        grad = torch.autograd.grad((actual * derivative).sum(), weight)[0]
        torch.testing.assert_close(actual, native)
        torch.testing.assert_close(grad, reference)
        assert len(hits) == 1
        for mode in (torch.no_grad(), torch.inference_mode()):
            with mode:
                # Default schema arguments may be omitted by the dispatcher.
                output = torch.ops.aten.embedding(weight, ids)
                torch.testing.assert_close(output, native)
        assert len(hits) == 3
    finally:
        lib._destroy()


@pytest.mark.parametrize("which", ["out", "probs", "both"])
@pytest.mark.parametrize("gqa,mask_kind", [(False, "none"), (False, "float"), (False, "bool"), (True, "float")])
@pytest.mark.parametrize("backend_name", ["p800_fast_level", "torch_level"])
def test_sdpa_real_dispatcher_both_output_gradients(monkeypatch, which, gqa, mask_kind, backend_name):
    backend = importlib.import_module("ops.sdpa_math.kernel." + backend_name)
    torch.set_num_threads(1)
    q = torch.linspace(-.4, .5, 24, dtype=torch.float64).reshape(1, 2, 3, 4).requires_grad_()
    kv_heads = 1 if gqa else 2
    k = torch.linspace(.1, .7, kv_heads * 12, dtype=torch.float64).reshape(1, kv_heads, 3, 4).requires_grad_()
    v = (k.detach() * .9).requires_grad_()
    mask = None
    if mask_kind == "float":
        mask = torch.tensor([[0., -.1, .2]], dtype=torch.float64, requires_grad=True)
    elif mask_kind == "bool":
        mask = torch.tensor([[True, False, True]])
    inputs = [q, k, v] + ([mask] if mask_kind == "float" else [])
    def loss(out, probs):
        # Nonconstant probability weights exercise its softmax Jacobian.
        weights = torch.arange(probs.numel(), dtype=probs.dtype).reshape(probs.shape) * .03
        return ((out.square().sum() if which != "probs" else 0)
                + ((probs * weights).sum() if which != "out" else 0))
    # The public SDPA boolean keep-mask contract is recorded by this operator.
    # Private native math takes additive bias, so normalize its reference input.
    reference_mask = torch.where(mask, 0., float("-inf")).to(q.dtype) if mask_kind == "bool" else mask
    expected = torch.ops.aten._scaled_dot_product_attention_math(q, k, v, reference_mask, enable_gqa=gqa)
    expected_grads = torch.autograd.grad(loss(*expected), inputs, allow_unused=True, materialize_grads=True)
    fn = adapter(monkeypatch, "sdpa_math", backend)
    lib = torch.library.Library("aten", "IMPL")
    try:
        lib.impl("_scaled_dot_product_attention_math", fn, "CPU")
        lib.impl("_scaled_dot_product_attention_math", fn, "AutogradCPU")
        actual = torch.ops.aten._scaled_dot_product_attention_math(q, k, v, mask, enable_gqa=gqa)
        actual_grads = torch.autograd.grad(loss(*actual), inputs)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        for a, b in zip(actual_grads, expected_grads):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-8)
        for mode in (torch.no_grad(), torch.inference_mode()):
            with mode:
                out, probs = torch.ops.aten._scaled_dot_product_attention_math(q, q, q)
                assert out.shape == q.shape and probs.shape == (1, 2, 3, 3)
    finally:
        lib._destroy()


def test_source_private_symbols_and_standalone_compatibility():
    from ops.sdpa_math import register
    assert callable(register._fwd)
    assert callable(register._p800_fast_backward)
    assert issubclass(register._SDPAMath_A1_Function, torch.autograd.Function)
    root = Path(__file__).resolve().parents[2]
    for op in ("embedding", "sdpa_math"):
        result = subprocess.run([sys.executable, "-I", "-c",
            "import sys; sys.path.insert(0, " + repr(str(root / "ops" / op)) + "); "
            "import register; assert callable(register.register_a1)"], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


def test_embedding_backend_is_bound_per_registration(embedding_backend):
    from ops.embedding.kernel.autograd import apply
    w = torch.ones(4, 2, requires_grad=True)
    indices = torch.tensor([1, 1])
    result = apply(embedding_backend, w, indices, scale_grad_by_freq=True)
    other = SimpleNamespace(embedding=embedding_backend.embedding,
        embedding_backward=lambda *a: torch.full_like(w, 99.))
    second = apply(other, w, indices)
    grad = torch.autograd.grad(result.sum(), w)[0]
    assert grad[1].tolist() == [1., 1.]
    assert torch.autograd.grad(second.sum(), w)[0][0].tolist() == [99., 99.]


@pytest.mark.parametrize("case", ["causal", "explicit-dropout", "broadcast-mask"])
def test_sdpa_shared_gradient_numerical_check(case):
    from ops.sdpa_math.kernel.autograd import apply
    from ops.sdpa_math.kernel.p800_fast_level import sdpa_math_p800_fast
    torch.set_num_threads(1)
    q = torch.linspace(-.3, .4, 8, dtype=torch.float64).reshape(1, 1, 2, 4).requires_grad_()
    k = (q.detach() * .8).requires_grad_()
    v = (q.detach() * .7).requires_grad_()
    mask = torch.tensor([[.0, -.2]], dtype=torch.float64, requires_grad=True)
    dropmask = torch.tensor([[[[1, 0], [1, 1]]]], dtype=torch.bool)
    def fn(q, k, v, mask):
        return apply(sdpa_math_p800_fast, "p800", q, k, v,
            mask if case == "broadcast-mask" else None,
            .3 if case == "explicit-dropout" else 0., case == "causal",
            dropmask if case == "explicit-dropout" else None, scale=.7)
    assert torch.autograd.gradcheck(fn, (q, k, v, mask), eps=1e-6, atol=1e-5, rtol=1e-3)


def test_embedding_sparse_backward_keeps_explicit_boundary(embedding_backend):
    from ops.embedding.kernel.autograd import apply
    weight = torch.ones(3, 2, requires_grad=True)
    output = apply(embedding_backend, weight, torch.tensor([1]), sparse=True)
    with pytest.raises(NotImplementedError, match="dense backward only"):
        output.sum().backward()


def test_source_sdpa_registration_keeps_default_signature_and_counter():
    from ops.sdpa_math import register
    q = torch.tensor([-.2, .1, .3, .4], dtype=torch.float64).reshape(1, 1, 1, 4).requires_grad_()
    expected = torch.ops.aten._scaled_dot_product_attention_math(q, q, q)
    reference_grad = torch.autograd.grad(expected[0].sum() + expected[1].sum(), q)[0]
    counter = {"n": 0}
    libs = register.register_a1("CPU", counter=counter, impl="torch")
    try:
        actual = torch.ops.aten._scaled_dot_product_attention_math(q, q, q)
        grad = torch.autograd.grad(actual[0].sum() + actual[1].sum(), q)[0]
        torch.testing.assert_close(grad, reference_grad)
        assert counter["n"] == 1
        with torch.inference_mode():
            torch.ops.aten._scaled_dot_product_attention_math(q, q, q)
        assert counter["n"] == 2
    finally:
        for lib in libs:
            lib._destroy()
