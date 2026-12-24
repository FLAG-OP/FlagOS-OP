"""Kunlunxin P800: gradients for the ``values`` of CSR/CSC tensors (issue #88).

``torch.sparse_csr_tensor(crow, col, values[, size])`` dispatches
``aten::sparse_compressed_tensor.comp_plain_value_size`` (explicit size) or
``aten::sparse_compressed_tensor.comp_plain_value`` (inferred size). The generated backward
of both is ``sparse_mask(grad.to_dense(), self).values()``, and the ``aten::sparse_mask`` of
the XMLIR 1.0.0.1 builds needs a bool ``index_add_`` that they do not implement::

    [XDNN_UNIMPLEMENTED] scalar type of (ret, index) : (kbool, kint64) combined is unsupported
    RuntimeError: [NOT IMPLEMENTED]: error code= 4(.../aten_capture/eager_customized/index_add.cpp:214)

Any gradient that flows back to the ``values`` leaf of a CSR tensor therefore fails on that
stack, although the CSR SpMM implementation's own forward and backward are correct.

The candidate registers ``aten::_sparse_mm`` for P800. At that moment ``runtime._merge``
asks this module to replace the constructors' AutogradCUDA kernels with ones that keep the
gradient entries sitting on the tensor's own sparsity pattern:

* the gradient carries the same pattern (every SpMM backward does): ``grad.values()``;
* any other CSR/CSC gradient: gather the pattern positions from the dense gradient;
* block-compressed layouts are not covered: the stock formula is reproduced and its own
  error surfaces, exactly as without this module.

Installation is gated three ways and recorded in ``flagos_op.status()``:

1. the request comes from registering the P800 ``spmm`` entry (``runtime._merge``);
2. the installed ``xmlir`` distribution is one of ``AFFECTED_XMLIR``;
3. a capability probe confirms that the stock backward really fails.

``FLAGOS_OP_DISABLE=1`` and uninstalling the wheel keep the stock kernels untouched. The
override is process-wide and cannot be revoked inside a process; a build that fixes the
vendor gap makes the probe pass and the override is not installed. This is a workaround
for a vendor gap, not a fix of it.

Importing this module never imports torch: the candidate's startup hook relies on that.
"""
import importlib.util
import sys
from importlib import metadata

# Constructor overload -> the schema carries ``SymInt[] size``.
OPS = {"sparse_compressed_tensor.comp_plain_value_size": True,
       "sparse_compressed_tensor.comp_plain_value": False}
# Resolved on every call so that CPU tests can point them at CPU.
_DISPATCH_KEY = "AutogradCUDA"
_BACKEND_KEY = "CUDA"
# Vendor builds whose ``aten::sparse_mask`` needs the unsupported bool ``index_add_``.
AFFECTED_XMLIR = ("1.0.0.1",)
# Signatures of the known stock failure, checked by the capability probe.
_FAILURE_SIGNATURES = ("not implemented", "index_add", "sparse_mask", "unimplemented")

_LIBRARY = None
_FUNCTIONS = {}
_RECORD = {"state": "not_requested", "reason": None, "xmlir": None,
           "probe": None, "probe_after_install": None, "operators": []}


def _keyset(torch):
    return torch._C.DispatchKeySet(getattr(torch._C.DispatchKey, _BACKEND_KEY))


def _as_layout(torch, layout):
    # The schema carries ``int layout``; the dispatcher hands Layout objects to Python.
    return layout if isinstance(layout, torch.layout) else torch.layout(int(layout))


def _stock_values_gradient(torch, grad, compressed_indices, plain_indices, layout, size,
                           block_shape):
    """Layouts this module does not cover: reproduce ``sparse_mask(grad, self).values()``.

    On an affected stack that is the stock NOT IMPLEMENTED failure; on a healthy stack it
    is the stock result.
    """
    if size is None:
        raise NotImplementedError(
            "block-compressed layouts need an explicit size; this gradient is not covered")
    dense = grad if grad.layout == torch.strided else grad.to_dense()
    pattern = torch.sparse_compressed_tensor(
        compressed_indices, plain_indices,
        torch.ones((plain_indices.numel(), *block_shape), dtype=torch.bool,
                   device=plain_indices.device),
        size, layout=layout)
    return torch.ops.aten.sparse_mask(dense, pattern).values()


def values_gradient(grad, compressed_indices, plain_indices, layout, size=None, block_shape=()):
    """Gradient of ``values`` for one constructor call; equals ``sparse_mask(grad, self).values()``.

    ``size`` and ``block_shape`` are only needed by the fallback for layouts this module
    does not cover.
    """
    torch = sys.modules["torch"]
    is_csr = layout == torch.sparse_csr
    if not is_csr and layout != torch.sparse_csc:
        return _stock_values_gradient(torch, grad, compressed_indices, plain_indices, layout,
                                      size, block_shape)
    if grad.layout == layout:
        # crow_indices()/col_indices() are CSR accessors; CSC has ccol_indices()/row_indices().
        if is_csr:
            grad_compressed, grad_plain = grad.crow_indices(), grad.col_indices()
        else:
            grad_compressed, grad_plain = grad.ccol_indices(), grad.row_indices()
        if (torch.equal(grad_compressed, compressed_indices)
                and torch.equal(grad_plain, plain_indices)):
            return grad.values()
    dense = grad if grad.layout == torch.strided else grad.to_dense()
    # the number of leading entries comes from the pointers, not from the gradient
    leading = compressed_indices.numel() - 1
    counts = (compressed_indices[1:] - compressed_indices[:-1]).long()
    rows = torch.repeat_interleave(torch.arange(leading, device=dense.device), counts)
    return dense[rows, plain_indices] if is_csr else dense[plain_indices, rows]


def autograd_function(torch, with_size):
    """Forward unchanged (a redispatch to the vendor kernel); backward without sparse_mask."""
    with_size = bool(with_size)
    if with_size not in _FUNCTIONS:
        op = torch.ops.aten.sparse_compressed_tensor.comp_plain_value_size if with_size \
            else torch.ops.aten.sparse_compressed_tensor.comp_plain_value

        class SparseCompressedTensorAutograd(torch.autograd.Function):
            @staticmethod
            def forward(ctx, compressed_indices, plain_indices, values, *rest):
                if with_size:
                    size, dtype, layout, device, pin_memory = rest
                else:
                    size, (dtype, layout, device, pin_memory) = None, rest
                ctx.save_for_backward(compressed_indices, plain_indices)
                ctx.layout = _as_layout(torch, layout)
                ctx.size = None if size is None else tuple(int(s) for s in size)
                ctx.block_shape = tuple(values.shape[1:])
                args = (compressed_indices, plain_indices, values) + ((size,) if with_size else ())
                return op.redispatch(_keyset(torch), *args, dtype=dtype, layout=layout,
                                     device=device, pin_memory=pin_memory)

            @staticmethod
            def backward(ctx, grad):
                compressed_indices, plain_indices = ctx.saved_tensors
                grad_values = values_gradient(grad, compressed_indices, plain_indices,
                                              ctx.layout, ctx.size, ctx.block_shape)
                return (None, None, grad_values) + (None,) * (1 if with_size else 0) + (None,) * 4

        _FUNCTIONS[with_size] = SparseCompressedTensorAutograd
    return _FUNCTIONS[with_size]


def _kernel_with_size(compressed_indices, plain_indices, values, size, *, dtype=None, layout=None,
                      device=None, pin_memory=False):
    return autograd_function(sys.modules["torch"], True).apply(
        compressed_indices, plain_indices, values, size, dtype, layout, device, pin_memory)


def _kernel_inferred_size(compressed_indices, plain_indices, values, *, dtype=None, layout=None,
                          device=None, pin_memory=False):
    return autograd_function(sys.modules["torch"], False).apply(
        compressed_indices, plain_indices, values, dtype, layout, device, pin_memory)


KERNELS = {True: _kernel_with_size, False: _kernel_inferred_size}


def probe(torch, device):
    """True when the stock backward for CSR ``values`` works on this stack.

    Runs the smallest CSR whose gradient needs the constructor's backward. The known
    failure propagates as a RuntimeError for the caller to classify.
    """
    crow = torch.tensor([0, 2, 3, 4], dtype=torch.int64, device=device)
    col = torch.tensor([0, 2, 1, 2], dtype=torch.int64, device=device)
    values = torch.tensor([.2, -.3, .4, .5], device=device, requires_grad=True)
    sparse = torch.sparse_csr_tensor(crow, col, values, size=(3, 3))
    (grad,) = torch.autograd.grad(sparse.values().square().sum(), (values,))
    return bool(torch.allclose(grad, 2 * values.detach()))


def _known_failure(exc):
    text = str(exc).lower()
    return isinstance(exc, RuntimeError) and any(token in text for token in _FAILURE_SIGNATURES)


def _run_probe(torch):
    """(stock_ok, note): True works, False the known failure, None an unknown error."""
    try:
        return probe(torch, "cuda"), "the stock backward works"
    except RuntimeError as exc:
        text = str(exc).strip()
        note = f"{type(exc).__name__}: {(text.splitlines() or [''])[0][:200]}"
        if _known_failure(exc):
            return False, "the stock backward fails: " + note
        return None, "the probe raised " + note


def gate_reason(*, stack, xmlir):
    """Why the companion must not be installed, or None when the gates pass."""
    if not stack:
        return "not a torch_xmlir stack"
    if xmlir not in AFFECTED_XMLIR:
        return f"xmlir {xmlir!r} is not in the known-affected set {list(AFFECTED_XMLIR)}"
    return None


def probe_verdict(stock_ok):
    """(state, reason) after the capability probe; ``gate_reason`` has passed."""
    if stock_ok is True:
        return "not_needed", "the stock CSR constructor backward works"
    if stock_ok is None:
        return "failed", "the capability probe raised an unknown error"
    return "install", "the stock CSR constructor backward fails"


def _xmlir_version():
    try:
        return metadata.version("xmlir")
    except metadata.PackageNotFoundError:
        return None


def status():
    return dict(_RECORD, installed=_LIBRARY is not None)


def ensure_installed():
    """Idempotent per process. Called by ``runtime._merge`` when the P800 ``spmm`` entry is selected."""
    global _LIBRARY
    if _LIBRARY is not None:
        return dict(_RECORD, state="installed", installed=True)
    torch = sys.modules.get("torch")
    stack = importlib.util.find_spec("torch_xmlir") is not None
    _RECORD.update(state="gated", reason=None, xmlir=_xmlir_version(), probe=None,
                   probe_after_install=None, operators=[])
    reason = gate_reason(stack=stack, xmlir=_RECORD["xmlir"])
    if reason is not None:
        _RECORD.update(state="gated", reason=reason)
        return dict(_RECORD, installed=False)
    stock_ok, note = _run_probe(torch)
    _RECORD["probe"] = note
    state, reason = probe_verdict(stock_ok)
    if state != "install":
        _RECORD.update(state=state, reason=reason)
        return dict(_RECORD, installed=False)
    _RECORD["reason"] = reason
    try:
        library = torch.library.Library("aten", "IMPL")
        for name, with_size in OPS.items():
            library.impl(name, KERNELS[with_size], _DISPATCH_KEY)
            _RECORD["operators"].append(name)
    except Exception as exc:  # noqa: BLE001 - report why; registered kernels stay
        _RECORD.update(state="failed", reason=f"registration failed: {type(exc).__name__}: {exc}")
        return dict(_RECORD, installed=_LIBRARY is not None)
    _LIBRARY = library
    stock_ok, note = _run_probe(torch)
    _RECORD["probe_after_install"] = note
    if stock_ok is not True:
        _RECORD.update(state="failed",
                       reason="installed, but the capability probe still does not pass: " + note)
        return dict(_RECORD, installed=True)
    _RECORD.update(state="installed", reason=None)
    return dict(_RECORD, installed=True)
