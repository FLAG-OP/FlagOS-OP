"""Kunlunxin P800: natural ``F.linear``/``nn.Linear`` route to the FlagGems
``linear`` entry (issue #88).

``torch_xmlir`` 1.0.0.1 replaces ``torch.nn.functional.linear`` and
``torch.nn.Linear.__call__`` at the Python layer
(``torch_xmlir/nn/linear.py``, ``F.linear is torch._C._nn.linear`` is
``False``).  The replacement calls ``hydrax.xaccelerator.linear`` by default,
so the natural call chain never touches the ``aten::linear`` dispatch entry and
the candidate's ``linear`` registration receives **zero** hits from real model
code (known-issues #27; acceptance evidence in #88 round 13).

The vendor module ships two official escape hatches, both read from the module
global ``force_nn_linear`` which is snapshotted at import time:

* ``FORCE_NN_LINEAR`` set to any value -> ``_linear`` returns
  ``torch._C._nn.linear(input, weight, bias)`` immediately, i.e. the natural
  chain goes back through ``aten::linear``;
* ``XMLIR_USE_HYDRA_LINEAR=0`` -> the ``LinearFunction`` fallback calling the
  private ``torch.ops.custom_ops.linear`` (still bypasses ``aten::linear``).

This module, asked by ``runtime._merge`` while the P800 ``linear`` entry is
being registered:

1. patches the module global ``torch_xmlir.nn.linear.force_nn_linear = "1"``
   (the runtime equivalent of the vendor env var, and effective for the
   already-imported module - spawned children re-import with the attribute
   patched through the same code path);
2. registers a composite ``aten::linear_backward`` kernel for the ``XPU`` and
   ``CPU`` keys.  ATen's derivative of ``aten::linear`` calls
   ``aten::linear_backward``, which the XMLIR 1.0.0.1 build does not implement
   for XPU and which has no CPU kernel either
   (``Could not run 'aten::linear_backward' with arguments from the 'CPU'
   backend``).  The composite decomposes into ``mm``/``sum`` following the ATen
   ``LinearBlas`` semantics; ``mm``/``sum`` dispatch to whatever kernels the
   current process provides (FlagGems or native), on the device the arguments
   carry - on this stack the derivative runs with CPU arguments, which the
   CPU kernel handles directly.

Gating and fallback mirror ``p800_csr_autograd``: the request must come from
the P800 ``linear`` entry, the XMLIR distribution must be ``1.0.0.1`` and the
vendor module must expose ``force_nn_linear``.  ``FLAGOS_OP_DISABLE=1`` and
uninstalling the wheel leave the vendor module untouched.  Removing the vendor
replacement in a future torch_xmlir makes this module a no-op via the module
attribute gate.

Importing this module never imports torch: the candidate's startup hook relies
on that.
"""
import importlib
import sys
from importlib import metadata

# Vendor builds whose Python replacement hides ``aten::linear`` from natural calls.
AFFECTED_XMLIR = ("1.0.0.1",)

_LIBRARY = None
_RECORD = {"state": "not_requested", "reason": None, "xmlir": None,
           "module_patch": None, "backward_registered": [], "operators": ["linear"]}


def _xmlir_version():
    try:
        return metadata.version("xmlir")
    except Exception:  # noqa: BLE001 - the distribution name differs between builds
        return None


def _vendor_module(torch):
    """The vendor replacement module, or ``None`` when absent/unpatchable."""
    try:
        module = importlib.import_module("torch_xmlir.nn.linear")
    except Exception:  # noqa: BLE001 - older stacks have no Python replacement
        return None
    if not hasattr(module, "force_nn_linear"):
        return None
    return module


def gate_reason(stack, xmlir, module):
    if not stack:
        return "torch_xmlir is not installed"
    if xmlir not in AFFECTED_XMLIR:
        return f"torch_xmlir version {xmlir!r} is not in {AFFECTED_XMLIR}"
    if module is None:
        return "torch_xmlir.nn.linear has no force_nn_linear module global"
    return None


def _linear_backward(input, grad_output, weight, output_mask=None, *extra):
    """Composite ``aten::linear_backward`` following ATen LinearBlas semantics.

    Argument order per the observed ATen derivative call:
    ``(input, grad_output, weight, output_mask)``; every tensor may be on any
    device - ``mm``/``sum`` dispatch on the argument device.
    """
    del extra
    mask = list(output_mask) if output_mask is not None else [True, True, True]
    input, grad_output, weight = input, grad_output, weight
    inp = input.reshape(-1, input.shape[-1])
    go = grad_output.reshape(-1, grad_output.shape[-1])
    grad_input = grad_weight = grad_bias = None
    if len(mask) < 1 or mask[0]:
        grad_input = go.mm(weight).view(*grad_output.shape[:-1], weight.shape[1])
    grad_weight = go.t().mm(inp) if (len(mask) >= 2 and mask[1]) else None
    if len(mask) < 3 or mask[2]:
        grad_bias = go.sum(0)
    return grad_input, grad_weight, grad_bias


def install(torch):
    """Patch the vendor module and register the composite backward."""
    global _LIBRARY
    module = _vendor_module(torch)
    module.force_nn_linear = "1"
    _RECORD["module_patch"] = "torch_xmlir.nn.linear.force_nn_linear='1'"
    library = torch.library.Library("aten", "IMPL")
    library.impl("linear_backward", _linear_backward, "XPU")
    library.impl("linear_backward", _linear_backward, "CPU")
    _RECORD["backward_registered"] = ["XPU", "CPU"]
    _LIBRARY = library


def ensure_installed():
    """Idempotent per process. Called by ``runtime._merge`` when the P800 ``linear`` entry is selected."""
    global _LIBRARY
    if _LIBRARY is not None:
        return dict(_RECORD, state="installed", installed=True)
    torch = sys.modules.get("torch")
    stack = importlib.util.find_spec("torch_xmlir") is not None
    xmlir = _xmlir_version()
    module = _vendor_module(torch) if stack else None
    _RECORD.update(state="gated", reason=None, xmlir=xmlir, module_patch=None,
                   backward_registered=[], operators=["linear"])
    reason = gate_reason(stack=stack, xmlir=xmlir, module=module)
    if reason is not None:
        _RECORD.update(state="gated", reason=reason)
        return dict(_RECORD, installed=False)
    _RECORD["reason"] = "natural F.linear/nn.Linear bypasses aten::linear on this stack"
    try:
        install(torch)
    except Exception as exc:  # noqa: BLE001 - report why; the patch may have landed
        _RECORD.update(state="failed",
                       reason=f"installation failed: {type(exc).__name__}: {exc}",
                       installed=_LIBRARY is not None)
        return dict(_RECORD)
    _RECORD.update(state="installed", installed=True)
    return dict(_RECORD, installed=True)
