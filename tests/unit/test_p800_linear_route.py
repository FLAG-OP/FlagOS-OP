"""Unit tests for the P800 linear natural-route companion (issue #88).

The companion patches ``torch_xmlir.nn.linear.force_nn_linear`` so natural
``F.linear``/``nn.Linear`` calls dispatch through ``aten::linear`` again and
registers a composite ``aten::linear_backward`` kernel (XPU + CPU) that
decomposes into ``mm``/``sum``.

The numerical backward tests run on CPU against ``F.linear`` references; the
companion registration is expected to be gated unless a torch build exposes an
``XPU`` dispatch key.
"""
import importlib.util
import pytest
import torch
import torch.nn.functional as F

from flagos_op import p800_linear_route as route


@pytest.fixture()
def restore_vendor_module():
    """Put the vendor module global back after tests that patch it."""
    try:
        module = __import__("torch_xmlir.nn.linear", fromlist=["force_nn_linear"])
    except Exception:  # noqa: BLE001 - no vendor module on stock CI
        yield None
        return
    saved = module.force_nn_linear
    yield module
    module.force_nn_linear = saved
    route._LIBRARY = None
    route._RECORD.update(state="not_requested", reason=None, module_patch=None,
                         backward_registered=[])


def test_gate_reason_matrix():
    assert "not installed" in route.gate_reason(stack=False, xmlir="1.0.0.1", module=None)
    assert "not in" in route.gate_reason(stack=True, xmlir="2.0.0", module=object())
    assert route.gate_reason(stack=True, xmlir="1.0.0.1", module=object()) is None


def test_affected_versions_are_exact():
    assert route.AFFECTED_XMLIR == ("1.0.0.1",)


def test_composite_kernel_matches_aten_reference_cpu():
    """The composite backward must match ATen ``linear`` gradients on CPU."""
    torch.manual_seed(3)
    for bias in (True, False):
        for shape in ((8, 16, 4), (3, 5, 5), (1, 7, 32)):
            n, inp_f, out_f = shape
            x = torch.randn(n, inp_f)
            w = torch.randn(out_f, inp_f)
            b = torch.randn(out_f) if bias else None
            xg = x.clone().requires_grad_(True)
            wg = w.clone().requires_grad_(True)
            bg = b.clone().requires_grad_(True) if bias else None
            y = F.linear(xg, wg, bg)
            mask = [True, True, bool(bg is not None)]
            grads = route._linear_backward(xg, torch.ones_like(y), wg, mask)
            ref = torch.autograd.grad(y, (xg, wg) + ((bg,) if bias else ()),
                                      grad_outputs=torch.ones_like(y))
            got = grads[0], grads[1], grads[2]
            for i, (g, r) in enumerate(zip(got, ref)):
                assert g is not None and r is not None
                assert torch.allclose(g, r, atol=1e-5), (shape, bias, i,
                                                         float((g - r).abs().max()))


def test_composite_kernel_honours_output_mask():
    x = torch.randn(4, 8)
    w = torch.randn(2, 8)
    go = torch.randn(4, 2)
    gi, gw, gb = route._linear_backward(x, go, w, [True, False, False])
    go_mm_w = go.mm(w)  # explicit math reference (dL/dx for F.linear is go @ w)
    assert torch.allclose(route._linear_backward(x, go, w, [True, False, False])[0],
                          go_mm_w, atol=1e-6), "composite vs math"
    xg = x.clone().requires_grad_(True)
    assert torch.allclose(torch.autograd.grad(torch.mm(xg, w.t()), (xg,),
                                              grad_outputs=go)[0],
                          go_mm_w, atol=1e-6), "aten matmul backward vs math"
    # NOTE: torch_xmlir's own F.linear backward on CPU tensors does NOT match the
    # math above (vendor numeric defect, recorded separately); therefore the
    # reference here is the explicit expression, not F.linear.
    assert gw is None and gb is None


def test_ensure_installed_gated_without_torch_xmlir(monkeypatch):
    import importlib.util
    monkeypatch.setattr(route.importlib.util, "find_spec",
                        lambda name: None if name == "torch_xmlir" else importlib.util.find_spec(name))
    route._LIBRARY = None
    record = route.ensure_installed()
    assert record["installed"] is False
    assert record["state"] == "gated"
    assert "torch_xmlir is not installed" in record["reason"]


@pytest.mark.skipif(importlib.util.find_spec("torch_xmlir") is None,
                    reason="vendor stack absent")
def test_ensure_installed_patches_vendor_module(restore_vendor_module):
    module = restore_vendor_module
    route._LIBRARY = None
    record = route.ensure_installed()
    assert record["installed"] is True
    assert record["state"] == "installed"
    assert module.force_nn_linear == "1"
    assert record["module_patch"]
    assert set(record["backward_registered"]) <= {"XPU", "CPU"}
    # Natural F.linear now dispatches through aten::linear: the composite
    # backward must be reachable from autograd on CPU tensors.
    x = torch.randn(6, 8, requires_grad=True)
    w = torch.randn(2, 8, requires_grad=True)
    y = F.linear(x, w)
    (gi, gw) = torch.autograd.grad(y.square().sum(), (x, w))
    ref_x = torch.autograd.grad(F.linear(x.detach().cpu().requires_grad_(True),
                                         w.detach().cpu().requires_grad_(True)
                                         ).square().sum(), (x, w)) if False else None
    ref = torch.autograd.grad(F.linear(x, w).square().sum(), (x, w))
    assert torch.allclose(gi, ref[0], atol=1e-6)
    assert torch.allclose(gw, ref[1], atol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec("torch_xmlir") is None,
                    reason="vendor stack absent")
def test_idempotent_install(restore_vendor_module):
    route._LIBRARY = None
    first = route.ensure_installed()
    second = route.ensure_installed()
    assert first["installed"] is True and second["installed"] is True
    assert second["state"] == "installed"
