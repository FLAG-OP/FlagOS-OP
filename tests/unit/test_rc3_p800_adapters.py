"""CPU contract checks for the installed P800 entry factories."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace, ModuleType
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def adapters(monkeypatch):
    package = "rc3_adapter_contract"
    pkg = ModuleType(package)
    pkg.__path__ = [str(ROOT / "src/flagos_op")]
    monkeypatch.setitem(sys.modules, package, pkg)
    spec = importlib.util.spec_from_file_location(
        package + ".adapters", ROOT / "src/flagos_op/adapters.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def entry(operator, schema=None, registration="device"):
    return dict(operator=operator, schema=schema or operator,
                backend="p800_kunlunxin", registration=registration)


@pytest.mark.parametrize("op,schema,symbol", [
    ("linear", "linear", "linear_p800_direct"),
    ("native_layer_norm", "native_layer_norm.out", "native_layer_norm_p800_direct_out"),
    ("softmax", "softmax.int", "softmax_p800_direct"),
    ("_softmax", "_softmax.out", "_softmax_p800_direct_out"),
])
def test_p800_selects_actual_backend_symbols(adapters, monkeypatch, op, schema, symbol):
    sentinel = lambda *args, **kwargs: (args, kwargs)
    monkeypatch.setattr(adapters, "import_module", lambda *a: SimpleNamespace(**{symbol: sentinel}))
    assert adapters.make(entry(op, schema)) is sentinel


def test_p800_layer_norm_schema_defaults(adapters, monkeypatch):
    calls = []
    def direct(*args):
        calls.append(args)
        return args[0]
    monkeypatch.setattr(adapters, "import_module", lambda *a: SimpleNamespace(layer_norm_p800_direct=direct))
    x = torch.randn(2, 8)
    fn = adapters.make(entry("layer_norm"))
    assert fn(x, [8]) is x
    assert calls[-1][1:] == ([8], None, None, 1e-5)
    assert fn(x, [8], eps=.01, cudnn_enable=False) is x
    assert calls[-1][-1] == .01


def gelu_backend():
    keys = torch._C.DispatchKeySet(torch._C.DispatchKey.CPU)
    def forward(x, approximate):
        return torch.ops.aten.gelu.default.redispatch(keys, x, approximate=approximate)
    def backward(g, x, approximate):
        return torch.ops.aten.gelu_backward.default.redispatch(
            keys, g, x, approximate=approximate)
    return SimpleNamespace(gelu=forward, gelu_backward=backward)


@pytest.mark.parametrize("mode", ["none", "tanh"])
def test_p800_gelu_real_autograd_dispatch_and_native_inference(adapters, monkeypatch, mode):
    backend = gelu_backend()
    monkeypatch.setattr(adapters, "import_module", lambda *a: backend)
    fn = adapters.make(entry("gelu", registration="autograd"))
    x = torch.linspace(-16, 16, 31, requires_grad=True)
    reference = torch.nn.functional.gelu(x, approximate=mode)
    expected, = torch.autograd.grad(reference.sum(), x)
    hits = []
    def counted(*args, **kwargs):
        hits.append(1)
        return fn(*args, **kwargs)
    lib = torch.library.Library("aten", "IMPL")
    try:
        lib.impl("gelu", counted, "AutogradCPU")
        out = torch.nn.functional.gelu(x, approximate=mode)
        grad, = torch.autograd.grad(out.sum(), x)
        torch.testing.assert_close(out, reference)
        torch.testing.assert_close(grad, expected)
        assert len(hits) == 1
        with torch.no_grad():
            torch.testing.assert_close(torch.nn.functional.gelu(x, approximate=mode), reference)
        assert len(hits) == 2
        with torch.inference_mode():
            torch.testing.assert_close(torch.nn.functional.gelu(x, approximate=mode), reference)
        assert len(hits) == 2  # inference deliberately retains the native base key
    finally:
        lib._destroy()
    assert not hasattr(backend, "_BASE_KEY_REGISTERED")


@pytest.mark.parametrize("registration", ["device", "paired"])
def test_p800_gelu_rejects_recursive_base_registration(adapters, monkeypatch, registration):
    monkeypatch.setattr(adapters, "import_module", lambda *a: gelu_backend())
    with pytest.raises(ValueError, match="autograd-only"):
        adapters.make(entry("gelu", registration=registration))


@pytest.fixture
def runtime(monkeypatch):
    import flagos_op.runtime as runtime
    monkeypatch.setattr(runtime, "_STATE", {"operators": {}, "native_preserved": {}})
    monkeypatch.setattr(runtime, "_OWNERS", {})
    return runtime


def merge_fixture(runtime, monkeypatch, *, profile="p800-kunlunxin-gems5",
                  include=None, exclude=None, version="5.0.0", unavailable=False):
    def host(x):
        return x
    config = [(s, host) for s in ("gelu", "gelu_backward", "native_layer_norm",
              "native_layer_norm_backward", "_softmax", "_softmax_backward_data", "unrelated")]
    def factory(e):
        if unavailable:
            raise ImportError("unavailable backend")
        return lambda *a, **kw: None
    monkeypatch.setattr(runtime, "import_module", lambda *a: SimpleNamespace(make=factory))
    es = [dict(entry(op, schema), profile=profile, adapter="fake:make")
          for op, schema in (("gelu", "gelu"), ("layer_norm", "layer_norm"),
                             ("native_layer_norm", "native_layer_norm.out"),
                             ("softmax", "softmax.int"), ("_softmax", "_softmax.out"))]
    kwargs = {"user_include_ops": include or [], "user_exclude_ops": exclude or [],
              "full_config_by_func": {"layer_norm": [config[2]], "softmax": [config[4]],
                                      "backward_alias": [config[1], config[3], config[5]],
                                      "unrelated": [config[-1]]}}
    return runtime._merge(config, kwargs, es, version)


def test_full_p800_preserves_only_required_vendor_delegates(runtime, monkeypatch):
    config, kwargs = merge_fixture(runtime, monkeypatch)
    schemas = {x[0] for x in config}
    assert schemas == {"gelu", "layer_norm", "native_layer_norm.out", "softmax.int",
                       "_softmax.out", "unrelated"}
    assert set(runtime.status()["native_preserved"]) == {
        "gelu_backward", "native_layer_norm", "native_layer_norm_backward",
        "_softmax", "_softmax_backward_data"}
    assert not kwargs["full_config_by_func"]["backward_alias"]
    assert {x[0] for x in kwargs["full_config_by_func"]["layer_norm"]} == {"layer_norm"}
    assert {x[0] for x in kwargs["full_config_by_func"]["softmax"]} == {"softmax.int"}
    assert kwargs["full_config_by_func"]["unrelated"][0][0] == "unrelated"


@pytest.mark.parametrize("kwargs", [dict(profile="thead-ppu-c2"), dict(version="5.4.0"),
                                   dict(include=["unrelated"]),
                                   dict(exclude=["gelu", "layer_norm", "native_layer_norm", "softmax", "_softmax"])])
def test_other_platforms_versions_or_unselected_candidates_keep_host(runtime, monkeypatch, kwargs):
    config, _ = merge_fixture(runtime, monkeypatch, **kwargs)
    assert {"gelu_backward", "native_layer_norm", "_softmax"} <= {x[0] for x in config}
    assert runtime.status()["native_preserved"] == {}


def test_only_gelu_preserves_only_its_native_backward(runtime, monkeypatch):
    config, _ = merge_fixture(runtime, monkeypatch, include=["gelu"])
    assert "gelu_backward" not in {x[0] for x in config}
    assert {"native_layer_norm", "_softmax"} <= {x[0] for x in config}
    assert set(runtime.status()["native_preserved"]) == {"gelu_backward"}


def test_failed_adapter_does_not_filter_host(runtime, monkeypatch):
    with pytest.warns(RuntimeWarning, match="unavailable"):
        config, _ = merge_fixture(runtime, monkeypatch, unavailable=True)
    assert {"gelu_backward", "native_layer_norm", "_softmax"} <= {x[0] for x in config}
    assert runtime.status()["native_preserved"] == {}
