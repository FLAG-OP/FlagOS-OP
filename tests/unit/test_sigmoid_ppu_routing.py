"""CPU selector regressions: PPU is opt-in by vendor; P800 keeps priority."""
from __future__ import annotations

import importlib
import sys
import types

import pytest

# wt-2027-01-02-fix
# wt <liyanze1560495@hotmail.com>


@pytest.mark.parametrize("device_type,vendor,xmlir,expected", [
    ("cuda", "thead", False, "ppu"),
    ("cuda", "kunlunxin", True, "p800"),
    ("cuda", "thead", True, "p800"),
    ("cuda", "nvidia", False, None),
    ("cuda", None, False, None),
    ("cpu", "thead", False, None),
    ("npu", "thead", False, None),
])
def test_backend_selection_is_vendor_scoped(monkeypatch, device_type, vendor, xmlir, expected):
    from ops.sigmoid.kernel import backends

    fake_package = types.ModuleType("flag_gems")
    fake_package.__path__ = []
    fake_runtime = types.ModuleType("flag_gems.runtime")
    fake_runtime.device = types.SimpleNamespace(vendor_name=vendor)
    monkeypatch.setitem(sys.modules, "flag_gems", fake_package)
    monkeypatch.setitem(sys.modules, "flag_gems.runtime", fake_runtime)
    monkeypatch.setattr(backends.importlib.util, "find_spec", lambda name: object() if xmlir else None)
    ppu, p800 = object(), object()
    monkeypatch.setattr(backends.importlib, "import_module", lambda name:
                        types.SimpleNamespace(sigmoid_ppu=ppu) if name.endswith(".thead_ppu")
                        else types.SimpleNamespace(sigmoid_kunlunxin=p800))
    backends.get_impl.cache_clear()
    try:
        result = backends.get_impl(device_type)
        assert result is {"ppu": ppu, "p800": p800, None: None}[expected]
    finally:
        backends.get_impl.cache_clear()


def test_logical_override_preserves_physical_visibility(monkeypatch):
    from ops.sigmoid import _profile

    monkeypatch.setenv("SIGMOID_TEST_DEVICE", "cuda:0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    profile = _profile.load_profile("thead-ppu-c2")
    assert profile.torch_device == "cuda:0" and profile.visible_devices == "5"
    assert profile.raw["device"]["torch_device"] == "cuda:10"
    monkeypatch.delenv("SIGMOID_TEST_DEVICE")
    assert _profile.load_profile("thead-ppu-c2").torch_device == "cuda:10"
