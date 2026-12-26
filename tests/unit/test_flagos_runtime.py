"""CPU-only registrar simulations for the supported upstream API families."""
import importlib
import json
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def runtime(monkeypatch):
    import flagos_op.runtime as runtime
    monkeypatch.setattr(runtime, "_STATE", {"attached": False, "profile": None,
        "reason": "not imported", "versions": {}, "hardware": {}, "operators": {}, "registrations": 0})
    monkeypatch.setattr(runtime, "_OWNERS", {})
    return runtime


def fixture_gems(runtime, monkeypatch, version="5.4.0"):
    def host(x):
        return "host"
    host.__name__ = "gelu"
    def added(x):
        return x + 1
    adapters = SimpleNamespace(make=lambda entry: added)
    monkeypatch.setitem(sys.modules, "test_adapters", adapters)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="2.5.0"))
    config = [("gelu", host), ("other", host)]
    manifest = {"profiles": [{"name": "test", "flag_gems": version,
        "torch": "2.5.0", "vendor_names": ["testvendor"]}], "entries": [
        {"operator": "gelu", "schema": "gelu", "profile": "test", "adapter": "test_adapters:make"},
        {"operator": "sdpa_math", "schema": "private_math", "profile": "test", "adapter": "test_adapters:make"}]}
    monkeypatch.setattr(runtime, "_manifest", lambda: manifest)
    calls = []
    def registrar(config, **kwargs):
        calls.append((config, kwargs))
        return SimpleNamespace(config=config, kwargs=kwargs)
    lib = object()
    def enable(lib=lib, unused=None, registrar=registrar):
        return registrar(config, user_exclude_ops=unused or [], lib=lib)
    def only_enable(lib=lib, include=None, registrar=registrar):
        return registrar(config, user_include_ops=include or [], lib=lib,
                         full_config_by_func={"gelu": [config[0]]})
    gems = SimpleNamespace(__version__=version, runtime=SimpleNamespace(
        device=SimpleNamespace(name="cuda", vendor_name="testvendor")),
        enable=enable, only_enable=only_enable)
    return gems, calls, manifest, lib


@pytest.mark.parametrize("version", ["4.2.0", "5.0.0", "5.3.0", "5.4.0"])
def test_merge_replaces_and_adds_using_same_library(runtime, monkeypatch, version):
    gems, calls, _, lib = fixture_gems(runtime, monkeypatch, version)
    runtime.attach(gems)
    original = gems.enable
    runtime.attach(gems)
    assert gems.enable is original
    gems.enable()
    config, kwargs = calls[-1]
    assert kwargs["lib"] is lib
    assert [x[0] for x in config] == ["gelu", "other", "private_math"]
    assert config[0][1](2) == 3
    assert config[1][1](2) == "host"
    assert runtime.status()["operators"]["gelu"]["hits"] == 1
    json.dumps(runtime.status())


def test_include_mapping_and_exclude(runtime, monkeypatch):
    gems, calls, _, _ = fixture_gems(runtime, monkeypatch)
    runtime.attach(gems)
    gems.only_enable(include=["private_math"])
    config, kwargs = calls[-1]
    assert "private_math" in kwargs["full_config_by_func"]
    assert kwargs["full_config_by_func"]["private_math"][0][1](3) == 4
    gems.enable(unused=["gelu", "sdpa_math"])
    config, _ = calls[-1]
    assert config[0][1](3) == "host"
    assert len(config) == 2


def test_unsupported_identity_preserves_original(runtime, monkeypatch):
    gems, calls, _, _ = fixture_gems(runtime, monkeypatch)
    gems.runtime.device.vendor_name = "nvidia"
    original = gems.enable
    runtime.attach(gems)
    assert gems.enable is original
    assert not runtime.status()["attached"]
    assert "matched" in runtime.status()["reason"]


def test_failure_retains_host(runtime, monkeypatch):
    gems, calls, manifest, _ = fixture_gems(runtime, monkeypatch)
    manifest["entries"][0]["adapter"] = "nonexistent_flagos_module:make"
    runtime.attach(gems)
    with pytest.warns(RuntimeWarning, match="unavailable"):
        gems.enable()
    assert calls[-1][0][0][1](1) == "host"
    assert runtime.status()["operators"]["gelu"]["state"] == "unavailable"


def test_context_library_lifetime_owned_by_host(runtime, monkeypatch):
    gems, calls, _, _ = fixture_gems(runtime, monkeypatch)
    class Context:
        def __enter__(self):
            self.lib = object()
            gems.only_enable(lib=self.lib, include=["gelu"])
            return self
        def __exit__(self, *args):
            self.destroyed = True
    gems.use_gems = Context
    runtime.attach(gems)
    assert gems.use_gems is Context
    with gems.use_gems() as context:
        assert calls[-1][1]["lib"] is context.lib
    assert context.destroyed
    assert runtime.status()["operators"]["gelu"]["state"] == "context_exited"


def test_bootstrap_does_not_import_torch_in_fresh_process():
    import os
    import subprocess
    result = subprocess.run([sys.executable, "-S", "-c",
        "import flagos_op.bootstrap as b; b.install(); b.install(); import sys; "
        "assert 'torch' not in sys.modules; assert 'flag_gems' not in sys.modules; "
        "assert sum(bool(getattr(f, '_flagos_op_hook', False)) for f in sys.meta_path)==1"],
        env={**os.environ, "PYTHONPATH": str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'src')},
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_conditions_and_cpp_host_ownership_preserved(runtime, monkeypatch):
    gems, calls, _, _ = fixture_gems(runtime, monkeypatch)
    original_registrar = gems.enable.__defaults__[-1]
    def registrar(config, **kwargs):
        return original_registrar(config, **kwargs)
    # The merge copies condition metadata, without changing host source config.
    host = lambda x: x
    condition = lambda: False
    source = [("gelu", host, condition)]
    manifest = runtime._manifest()
    merged, _ = runtime._merge(source, {"lib": object()}, manifest["entries"], "5.4.0")
    assert merged[0][2] is condition
    assert source[0][1] is host
    merged, _ = runtime._merge(source, {"cpp_patched_ops": ["gelu"]}, manifest["entries"], "5.4.0")
    assert merged[0][1] is host


def test_legacy_42_registrar_keywords(runtime, monkeypatch):
    gems, calls, manifest, lib = fixture_gems(runtime, monkeypatch, "4.2.0")
    def register(config, user_unused_ops_list=None, cpp_patched_ops_list=None, lib=None):
        calls.append((config, {"lib": lib, "unused": user_unused_ops_list}))
    def enable(lib=lib, unused=None, registrar=register):
        registrar([("gelu", lambda x: "host")],
                  user_unused_ops_list=unused or [], cpp_patched_ops_list=[], lib=lib)
    gems.enable = enable
    del gems.only_enable
    runtime.attach(gems)
    gems.enable()
    assert calls[-1][1]["lib"] is lib
    assert calls[-1][0][0][1](1) == 2


def test_legacy_42_explicit_lists_use_original_registrar_and_context(runtime, monkeypatch):
    gems, calls, _, lib = fixture_gems(runtime, monkeypatch, "4.2.1rc0")
    del gems.only_enable

    def register(config, user_unused_ops_list=None, cpp_patched_ops_list=None, lib=None):
        calls.append((config, lib, user_unused_ops_list))

    def original(lib=lib, unused=None, registrar=register):
        registrar([("gelu", lambda x: "old"), ("unrelated", lambda x: "other")],
                  user_unused_ops_list=unused or [], cpp_patched_ops_list=[], lib=lib)

    class LegacyContext:
        def __init__(self, unused=None):
            self.lib = object()
            self.unused = unused
            self.registrar = register

        def __enter__(self):
            gems.enable(lib=self.lib, unused=self.unused, registrar=self.registrar)
            return self

        def __exit__(self, *args):
            del self.lib

    gems.enable = original
    gems.use_gems = LegacyContext
    runtime.attach(gems)
    gems.only_enable(include=["private_math"])
    assert [item[0] for item in calls[-1][0]] == ["private_math"]
    assert calls[-1][0][0][1](3) == 4
    with gems.use_gems(include=["gelu"]) as ctx:
        config, owner, _ = calls[-1]
        assert [item[0] for item in config] == ["gelu"]
        assert owner is ctx.lib
        assert config[0][1](3) == 4
    assert runtime.status()["operators"]["gelu"]["state"] == "context_exited"
    with gems.use_gems(unused=["unrelated"]):
        assert calls[-1][2] == ["unrelated"]
    with pytest.raises(TypeError, match="explicit list"):
        gems.only_enable(include="file.yaml")
    before = len(calls)
    with pytest.warns(RuntimeWarning):
        gems.only_enable(include=[])
    assert len(calls) == before


@pytest.mark.parametrize(("device", "policy", "expected"), [
    ("CPU", "paired", ["AutogradCPU", "CPU"]),
    ("CUDA", "paired", ["AutogradCUDA", "CUDA"]),
    ("PrivateUse1", "autograd", ["AutogradPrivateUse1"]),
    ("CUDA", "autograd", ["AutogradCUDA"]),
    ("CUDA", "device", ["CUDA"]),
])
def test_platform_specific_registration_uses_shared_library(runtime, device, policy, expected):
    calls = []
    lib = runtime._DispatchLibrary(SimpleNamespace(impl=lambda op, fn, key: calls.append(key)))
    def kernel(x):
        return x
    kernel._flagos_registration = policy
    kernel._flagos_record = {"registered_keys": []}
    lib.impl("op", kernel, device)
    lib.impl("op", kernel, device)
    assert calls == expected
    assert kernel._flagos_record["registered_keys"] == expected


def test_device_only_selection_records_key_on_host_library(runtime, monkeypatch):
    gems, _, _, _ = fixture_gems(runtime, monkeypatch)
    calls = []
    lib = SimpleNamespace(impl=lambda op, fn, key: calls.append((op, fn(1), key)))
    def registrar(config, **kwargs):
        for op, fn in kwargs["full_config_by_func"]["gelu"]:
            kwargs["lib"].impl(op, fn, "CUDA")
    runtime.attach(gems)
    gems.only_enable(lib=lib, include=["gelu"], registrar=registrar)
    assert calls == [("gelu", 2, "CUDA")]
    assert runtime.status()["operators"]["gelu"]["registered_keys"] == ["CUDA"]


def test_extra_keys_only_on_supported_registrar(runtime, monkeypatch):
    gems, calls, manifest, lib = fixture_gems(runtime, monkeypatch)
    manifest["entries"][0]["extra_dispatch_keys"] = ["AutogradCUDA"]
    runtime.attach(gems)
    gems.enable()
    assert calls[-1][0][0][3] == ("AutogradCUDA",)


def test_actual_import_hook_wraps_module_after_exec(tmp_path):
    import os
    import subprocess
    source = tmp_path / "flag_gems.py"
    source.write_text("sentinel = 'module executed'\n")
    program = '''
import flagos_op.bootstrap as bootstrap
import flagos_op.runtime as runtime
seen = []
runtime.attach = lambda module: seen.append(module.sentinel)
bootstrap.install()
import flag_gems
assert seen == ['module executed']
'''
    root = __import__('pathlib').Path(__file__).resolve().parents[2] / 'src'
    result = subprocess.run([sys.executable, "-S", "-c", program],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(root)])},
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_hardware_model_identity_and_failure_counts(runtime, monkeypatch):
    gems, calls, manifest, _ = fixture_gems(runtime, monkeypatch)
    manifest["profiles"][0]["model_names"] = ["ZW810"]
    sys.modules["torch"].cuda = SimpleNamespace(get_device_name=lambda: "T-Head ZW810E")
    runtime.attach(gems)
    assert runtime.status()["hardware"] == {"vendor_name": "testvendor", "device_name": "cuda",
        "model_name": "T-Head ZW810E", "model_error": None}
    gems.enable()
    fn = calls[-1][0][0][1]
    with pytest.raises(TypeError):
        fn(None)
    record = runtime.status()["operators"]["gelu"]
    assert record["hits"] == 0
    assert record["failures"] == 1
    assert record["state"] == "execution_failed"


def test_version_mismatch_does_not_patch(runtime, monkeypatch):
    gems, calls, manifest, _ = fixture_gems(runtime, monkeypatch)
    manifest["profiles"][0]["torch"] = "0.0.unsupported"
    original = gems.enable
    runtime.attach(gems)
    assert gems.enable is original


def test_legacy_extra_keys_remain_unavailable(runtime, monkeypatch):
    gems, calls, manifest, _ = fixture_gems(runtime, monkeypatch, "5.0.0")
    manifest["entries"][0]["extra_dispatch_keys"] = ["AutogradCUDA"]
    runtime.attach(gems)
    gems.enable()
    assert calls[-1][0][0][1](1) == "host"
    assert runtime.status()["operators"]["gelu"]["state"] == "unavailable"


def test_registrar_error_reported_and_propagated(runtime, monkeypatch):
    gems, calls, manifest, _ = fixture_gems(runtime, monkeypatch)
    runtime.attach(gems)
    def failing(config, **kwargs):
        raise RuntimeError("registration failed")
    with pytest.raises(RuntimeError, match="registration failed"):
        gems.enable(registrar=failing)
    assert runtime.status()["operators"]["gelu"]["state"] == "registration_failed"


def test_preserves_host_friendly_aliases_and_conditions(runtime, monkeypatch):
    _, _, manifest, _ = fixture_gems(runtime, monkeypatch)
    def gelu(x):
        return x
    def softmax_out(x):
        return x
    enabled = lambda: True
    disabled = lambda: False
    first = ("gelu", gelu, enabled, ("AutogradCPU",))
    alternate = ("gelu", gelu, disabled)
    unrelated = ("_softmax.out", softmax_out, enabled)
    source = [first, alternate, unrelated]
    host_mapping = {"gelu": [first, alternate], "gelu_friendly": [first, alternate],
                    "softmax": [unrelated], "softmax_out": [unrelated]}
    result, options = runtime._merge(source, {"user_include_ops": ["gelu_friendly", "softmax"],
        "full_config_by_func": host_mapping}, manifest["entries"], "5.4.0")
    mapping = options["full_config_by_func"]
    assert mapping["softmax"][0] is unrelated
    assert mapping["softmax_out"][0] is unrelated
    assert mapping["gelu_friendly"] == result[:2]
    assert result[0][2:] == first[2:]
    assert result[1][2] is disabled
    assert result[0][1](2) == 3
    assert result[1][1](2) == 3
    assert source[0] is first and host_mapping["gelu"][0] is first


def test_new_schema_multiple_aliases_do_not_double_register(runtime, monkeypatch):
    _, _, manifest, _ = fixture_gems(runtime, monkeypatch)
    entries = [manifest["entries"][1]]
    include = ["private_math", "sdpa_math", "private_math"]
    config, kwargs = runtime._merge([], {"user_include_ops": include,
        "full_config_by_func": {}}, entries, "5.4.0")
    picked = [item for alias in kwargs["user_include_ops"] for item in kwargs["full_config_by_func"].get(alias, [])]
    assert len(config) == len(picked) == 1
    assert include == ["private_math", "sdpa_math", "private_math"]


def test_existing_candidate_aliases_select_one_replacement(runtime, monkeypatch):
    _, _, manifest, _ = fixture_gems(runtime, monkeypatch)
    def gelu(x):
        return x
    source = ("gelu", gelu, lambda: True)
    host_mapping = {"gelu": [source], "friendly_gelu": [source]}
    merged, kwargs = runtime._merge([source], {"user_include_ops": ["friendly_gelu", "gelu"],
        "full_config_by_func": host_mapping}, [manifest["entries"][0]], "5.4.0")
    selected = [item for alias in kwargs["user_include_ops"] for item in kwargs["full_config_by_func"][alias]]
    assert selected == merged
    assert selected[0][1](1) == 2
    assert host_mapping == {"gelu": [source], "friendly_gelu": [source]}


@pytest.mark.parametrize("aliases", [["private_math"], ["sdpa_math"], ["upstream_math"],
                                    ["private_math", "sdpa_math", "upstream_math"]])
def test_schema_and_operator_names_select_existing_host_alias(runtime, monkeypatch, aliases):
    _, _, manifest, _ = fixture_gems(runtime, monkeypatch)
    def upstream_math(x):
        return x
    source = ("private_math", upstream_math)
    host_mapping = {"upstream_math": [source]}
    config, kwargs = runtime._merge([source], {"user_include_ops": aliases,
        "full_config_by_func": host_mapping}, [manifest["entries"][1]], "5.4.0")
    selected = [item for alias in kwargs["user_include_ops"] for item in kwargs["full_config_by_func"][alias]]
    assert selected == config
    assert selected[0][1](4) == 5
    assert host_mapping == {"upstream_math": [source]}


def test_host_exclusion_and_cpp_masks_preserve_original_item(runtime, monkeypatch):
    _, _, manifest, _ = fixture_gems(runtime, monkeypatch)
    def gelu(x):
        return "host"
    source = ("gelu", gelu)
    for options in ({"user_exclude_ops": ["gelu"]}, {"cpp_patched_ops": ["gelu"]}):
        mapping = {"friendly_gelu": [source]}
        merged, kwargs = runtime._merge([source], {**options, "full_config_by_func": mapping},
                                        [manifest["entries"][0]], "5.4.0")
        assert merged[0] is source
        assert kwargs["full_config_by_func"]["friendly_gelu"][0] is source


def test_duplicate_candidate_schema_rejected_before_factories(runtime, monkeypatch):
    _, _, manifest, _ = fixture_gems(runtime, monkeypatch)
    entry = manifest["entries"][0]
    with pytest.raises(ValueError, match="Duplicate candidate schema"):
        runtime._merge([], {}, [entry, dict(entry)], "5.4.0")
    assert not runtime.status()["operators"]


def test_unknown_stack_still_records_detected_hardware(runtime, monkeypatch):
    gems, _, _, _ = fixture_gems(runtime, monkeypatch)
    gems.runtime.device.vendor_name = "unsupported-vendor"
    sys.modules["torch"].cuda = SimpleNamespace(get_device_name=lambda: "Unknown Accelerator")
    runtime.attach(gems)
    assert not runtime.status()["attached"]
    assert runtime.status()["hardware"]["model_name"] == "Unknown Accelerator"
    assert runtime.status()["hardware"]["vendor_name"] == "unsupported-vendor"
    json.dumps(runtime.status())


def test_model_probe_failure_is_explicit_and_does_not_match(runtime, monkeypatch):
    gems, _, manifest, _ = fixture_gems(runtime, monkeypatch)
    manifest["profiles"][0]["model_names"] = ["ZW810E"]
    def unavailable():
        raise RuntimeError("driver unavailable")
    sys.modules["torch"].cuda = SimpleNamespace(get_device_name=unavailable)
    runtime.attach(gems)
    assert not runtime.status()["attached"]
    assert runtime.status()["hardware"]["model_name"] is None
    assert "driver unavailable" in runtime.status()["hardware"]["model_error"]


def test_pinned_54_real_registrar_and_resolver(runtime, monkeypatch, tmp_path):
    """Optional upstream contract test against the inspected PPU source tree."""
    import ast
    import os
    import warnings
    from pathlib import Path
    if not os.environ.get("FLAGOS_TEST_FLAGGEMS_SOURCE"):
        pytest.skip("Set FLAGOS_TEST_FLAGGEMS_SOURCE to the audited FlagGems 5.4 source")
    root = Path(os.environ["FLAGOS_TEST_FLAGGEMS_SOURCE"])
    if not (root / "runtime/op_registrar.py").is_file():
        pytest.skip("Set FLAGOS_TEST_FLAGGEMS_SOURCE to the audited FlagGems 5.4 source")
    yaml = pytest.importorskip("yaml")
    namespace = {"warnings": warnings, "Path": Path, "yaml": yaml}
    for path, wanted in [(root / "runtime/op_registrar.py", {"GeneralOpRegistrar"}),
            (root / "config.py", {"resolve_user_setting", "load_enable_config_from_yaml"})]:
        tree = ast.parse(path.read_text())
        selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    registrar_class = namespace["GeneralOpRegistrar"]
    setting = tmp_path / "include.yaml"
    setting.write_text("include: [private_math, sdpa_math, private_math]\nexclude: [gelu]\n")
    includes = namespace["resolve_user_setting"](str(setting), "include")
    excludes = namespace["resolve_user_setting"](str(setting), "exclude")
    assert excludes == ["gelu"]
    _, _, manifest, _ = fixture_gems(runtime, monkeypatch)
    config, kwargs = runtime._merge([], {"user_include_ops": includes,
        "full_config_by_func": {}}, manifest["entries"], "5.4.0")
    registrar = object.__new__(registrar_class)
    registrar.config = config
    registrar.full_config_by_func = kwargs["full_config_by_func"]
    registrar.include_ops = kwargs["user_include_ops"]
    registrar.cpp_patched_ops = set()
    registrar.extract_include_config()
    assert len(registrar.include_config) == 1
    assert registrar.include_config[0][0] == "private_math"
    assert registrar.include_config[0][1](1) == 2
    # Exercise upstream alias extraction on an unrelated .out implementation.
    def softmax_out(x):
        return x
    item = ("_softmax.out", softmax_out, lambda: True)
    config, kwargs = runtime._merge([item], {"user_include_ops": ["softmax"],
        "full_config_by_func": {"softmax": [item], "softmax_out": [item]}}, manifest["entries"], "5.4.0")
    registrar.config = config
    registrar.full_config_by_func = kwargs["full_config_by_func"]
    registrar.include_ops = kwargs["user_include_ops"]
    registrar.extract_include_config()
    assert registrar.include_config == [("_softmax.out", softmax_out, ())]


def square_gems(runtime, monkeypatch, profile="ascend910", host=None, version="5.3.5"):
    """A FlagGems stand-in whose config carries the square family; torch stays real."""
    import torch

    def square(x):
        return x * x

    def square_out(x, *, out=None):
        return "out"

    def square_(x):
        return "inplace"

    config = [("gelu", lambda x: "gelu"), ("square", square), ("square.out", square_out),
              ("square_", square_)]
    if host is not None:
        config[1] = ("square", host) + tuple(config[1][2:])
    monkeypatch.setitem(sys.modules, "test_adapters", SimpleNamespace(make=lambda entry: lambda x: x))
    manifest = {"profiles": [{"name": profile, "flag_gems": version, "torch": torch.__version__,
        "vendor_names": ["testvendor"]}], "entries": [
        {"operator": "gelu", "schema": "gelu", "profile": profile, "adapter": "test_adapters:make"}]}
    monkeypatch.setattr(runtime, "_manifest", lambda: manifest)
    calls = []

    def registrar(cfg, **kwargs):
        calls.append((cfg, kwargs))
        return SimpleNamespace(config=cfg, kwargs=kwargs)

    lib = SimpleNamespace(impl=lambda op, fn, key: None)

    def enable(lib=lib, unused=None, registrar=registrar):
        return registrar(config, user_exclude_ops=unused or [], lib=lib)

    def only_enable(lib=lib, include=None, registrar=registrar):
        return registrar(config, user_include_ops=include or [], lib=lib,
                         full_config_by_func={"gelu": [config[0]], "square": [config[1]],
                                              "square_": [config[3]]})

    gems = SimpleNamespace(__version__=version, runtime=SimpleNamespace(
        device=SimpleNamespace(name="cuda", vendor_name="testvendor")),
        enable=enable, only_enable=only_enable)
    return gems, calls, config, lib


def test_square_companion_keeps_host_kernel_and_adds_input_gradient(runtime, monkeypatch):
    import torch
    gems, calls, config, _ = square_gems(runtime, monkeypatch)
    runtime.attach(gems)
    gems.enable()
    merged, _ = calls[-1]
    assert [item[0] for item in merged] == ["gelu", "square", "square.out", "square_"]
    companion = merged[1][1]
    assert companion is not config[1][1]
    assert merged[2][1] is config[2][1] and merged[3][1] is config[3][1]
    assert companion._flagos_registration == "paired"
    record = runtime.status()["autograd_companions"]["square"]
    assert (record["upstream"], record["state"], record["registered_keys"]) == ("square", "pending", [])
    assert "square" not in runtime.status()["operators"]
    json.dumps(runtime.status())
    value = torch.randn(4, 5, requires_grad=True)
    output = companion(value)
    torch.testing.assert_close(output, value.detach() * value.detach())
    (gradient,) = torch.autograd.grad(output.mean(), value)
    torch.testing.assert_close(gradient, 2 * value.detach() / value.numel())
    plain = torch.randn(4, 5)
    assert companion(plain).grad_fn is None
    with torch.no_grad():
        assert companion(value).grad_fn is None


def test_square_companion_preserves_host_condition_and_extra_keys(runtime, monkeypatch):
    gems, calls, config, _ = square_gems(runtime, monkeypatch)
    condition = lambda: True
    config[1] = ("square", config[1][1], condition, ("AutogradX",))
    runtime.attach(gems)
    gems.enable()
    item = calls[-1][0][1]
    assert item[2] is condition and item[3] == ("AutogradX",)


def test_square_companion_follows_include_and_exclude(runtime, monkeypatch):
    gems, calls, config, _ = square_gems(runtime, monkeypatch)
    runtime.attach(gems)
    gems.enable(unused=["square"])
    assert calls[-1][0][1][1] is config[1][1]
    assert runtime.status()["autograd_companions"] == {}
    gems.only_enable(include=["square"])
    merged, kwargs = calls[-1]
    assert kwargs["full_config_by_func"]["square"] == [merged[1]]
    assert merged[1][1] is not config[1][1]
    assert merged[2][1] is config[2][1]
    gems.only_enable(include=["gelu"])
    assert calls[-1][0][1][1] is config[1][1]
    assert runtime.status()["autograd_companions"] == {}


def test_square_companion_only_for_listed_profiles(runtime, monkeypatch):
    gems, calls, config, _ = square_gems(runtime, monkeypatch, profile="test")
    runtime.attach(gems)
    gems.enable()
    merged = calls[-1][0]
    assert [item[0] for item in merged] == [item[0] for item in config]
    assert [item[1:] for item in merged[1:]] == [item[1:] for item in config[1:]]
    assert runtime.status()["autograd_companions"] == {}


def test_square_companion_skips_host_entry_that_attaches_autograd(runtime, monkeypatch):
    def fixed(x):
        return x * x

    fixed.attaches_autograd = True
    gems, calls, _, _ = square_gems(runtime, monkeypatch, host=fixed)
    runtime.attach(gems)
    gems.enable()
    assert calls[-1][0][1][1] is fixed
    assert runtime.status()["autograd_companions"] == {}


def test_square_companion_registers_on_backend_and_autograd_keys(runtime, monkeypatch):
    gems, calls, _, _ = square_gems(runtime, monkeypatch)
    registered = []
    lib = SimpleNamespace(impl=lambda op, fn, key: registered.append((op, key)))

    def registrar(cfg, **kwargs):
        for op, fn, *rest in cfg:
            kwargs["lib"].impl(op, fn, "PrivateUse1")
        return SimpleNamespace(config=cfg)

    runtime.attach(gems)
    gems.enable(lib=lib, registrar=registrar)
    assert [key for op, key in registered if op == "square"] == ["AutogradPrivateUse1", "PrivateUse1"]
    assert [key for op, key in registered if op == "square_"] == ["PrivateUse1"]
    assert [key for op, key in registered if op == "gelu"] == ["PrivateUse1"]
    record = runtime.status()["autograd_companions"]["square"]
    assert (record["state"], record["registered_keys"]) == ("offered", ["AutogradPrivateUse1", "PrivateUse1"])
    registered.clear()

    def include_registrar(cfg, **kwargs):
        for op, fn, *rest in kwargs["full_config_by_func"]["square"]:
            kwargs["lib"].impl(op, fn, "PrivateUse1")
        return SimpleNamespace(config=cfg)

    # The companion alone is enough to route registration through the shared library.
    gems.only_enable(lib=lib, include=["square"], registrar=include_registrar)
    assert registered == [("square", "AutogradPrivateUse1"), ("square", "PrivateUse1")]


def test_square_companion_reports_registration_failure(runtime, monkeypatch):
    gems, _, _, _ = square_gems(runtime, monkeypatch)

    def impl(op, fn, key):
        if op == "square":
            raise RuntimeError("no autograd key")

    lib = SimpleNamespace(impl=impl)

    def registrar(cfg, **kwargs):
        for op, fn, *rest in cfg:
            kwargs["lib"].impl(op, fn, "PrivateUse1")

    runtime.attach(gems)
    with pytest.raises(RuntimeError, match="no autograd key"):
        gems.enable(lib=lib, registrar=registrar)
    record = runtime.status()["autograd_companions"]["square"]
    assert record["state"] == "registration_failed"
    assert "no autograd key" in record["reason"]


def test_square_companion_follows_context_lifetime(runtime, monkeypatch):
    gems, calls, _, _ = square_gems(runtime, monkeypatch)

    class Context:
        def __enter__(self):
            self.lib = SimpleNamespace(impl=lambda op, fn, key: None)
            gems.enable(lib=self.lib)
            return self

        def __exit__(self, *args):
            self.destroyed = True

    gems.use_gems = Context
    runtime.attach(gems)
    with gems.use_gems() as context:
        # The companion routes the host library through the shared wrapper.
        assert getattr(calls[-1][1]["lib"], "_lib", None) is context.lib
        assert runtime.status()["autograd_companions"]["square"]["state"] == "pending"
    assert context.destroyed
    assert runtime.status()["autograd_companions"]["square"]["state"] == "context_exited"


def test_legacy_42_host_square_replaced_or_kept_by_unused_list(runtime, monkeypatch):
    gems, calls, config, lib = square_gems(runtime, monkeypatch, version="4.2.0")

    def register(cfg, user_unused_ops_list=None, cpp_patched_ops_list=None, lib=None):
        calls.append((cfg, {"lib": lib, "unused": user_unused_ops_list}))

    def enable(lib=lib, unused=None, registrar=register):
        registrar(config, user_unused_ops_list=unused or [], cpp_patched_ops_list=[], lib=lib)

    gems.enable = enable
    del gems.only_enable
    runtime.attach(gems)
    gems.enable()
    assert calls[-1][0][1][1] is not config[1][1]
    assert calls[-1][0][1][1](3) == 9
    gems.enable(unused=["square"])
    assert calls[-1][0][1][1] is config[1][1]


# ---- P800 CSR constructor autograd companion (issue #88) -----------------------------

def _p800_fixture(runtime, monkeypatch, operators):
    """Profile p800-kunlunxin-gems5 whose candidate entries are ``operators``."""
    adapters = SimpleNamespace(make=lambda entry: (lambda *a, **k: "candidate"))
    monkeypatch.setitem(sys.modules, "test_adapters_p800", adapters)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="2.9.0+cu129"))
    config = [("gelu", lambda *a: "host"), ("other", lambda *a: "host")]
    by_operator = {"spmm": {"operator": "spmm", "schema": "_sparse_mm", "adapter": "test_adapters_p800:make",
                            "registration": "autograd"},
                   "gelu": {"operator": "gelu", "schema": "gelu", "adapter": "test_adapters_p800:make"}}
    manifest = {"profiles": [{"name": "p800-kunlunxin-gems5", "flag_gems": "5.0.0",
        "torch": "2.9.0+cu129", "vendor_names": ["kunlunxin"]}],
        "entries": [dict(by_operator[op], profile="p800-kunlunxin-gems5") for op in operators]}
    monkeypatch.setattr(runtime, "_manifest", lambda: manifest)
    calls = []
    def registrar(candidate, **kwargs):
        calls.append([item[0] for item in candidate])
        return SimpleNamespace(config=candidate, kwargs=kwargs)
    lib = SimpleNamespace(impl=lambda *a, **k: None)
    def enable(l=lib, unused=None, registrar=registrar):
        return registrar(config, user_exclude_ops=unused or [], lib=l)
    gems = SimpleNamespace(__version__="5.0.0", runtime=SimpleNamespace(
        device=SimpleNamespace(name="cuda", vendor_name="kunlunxin")), enable=enable)
    return gems, calls


@pytest.fixture
def companion(monkeypatch):
    import flagos_op.p800_csr_autograd as compat
    calls = []
    def record(*args, **kwargs):
        calls.append(1)
        return {"state": "installed", "reason": None, "installed": True}
    monkeypatch.setattr(compat, "ensure_installed", record)
    return calls


def test_p800_spmm_registration_requests_the_csr_companion(runtime, monkeypatch, companion):
    gems, calls = _p800_fixture(runtime, monkeypatch, ["spmm", "gelu"])
    runtime.attach(gems)
    gems.enable()
    assert companion == [1]
    assert runtime.status()["sparse_autograd_compat"]["state"] == "installed"
    assert sorted(calls[0]) == ["_sparse_mm", "gelu", "other"]
    json.dumps(runtime.status())  # the record stays serializable for flagos_op.status()


def test_companion_is_idempotent_across_enable_calls(runtime, monkeypatch, companion):
    gems, _ = _p800_fixture(runtime, monkeypatch, ["spmm"])
    runtime.attach(gems)
    gems.enable()
    gems.enable()
    # every registration asks; the companion itself decides whether anything is left to do
    assert companion == [1, 1]


def test_companion_is_not_requested_without_the_p800_spmm_entry(runtime, monkeypatch, companion):
    for operators in (["gelu"], []):
        gems, _ = _p800_fixture(runtime, monkeypatch, operators)
        runtime.attach(gems)
        gems.enable()
    assert companion == []


def test_companion_is_not_requested_for_other_profiles(runtime, monkeypatch, companion):
    gems, _ = _p800_fixture(runtime, monkeypatch, ["spmm"])
    manifest = runtime._manifest()
    for profile in manifest["profiles"]:
        profile["name"] = profile["vendor_names"][0] = "ascend910"
    for entry in manifest["entries"]:
        entry["profile"] = "ascend910"
    gems.runtime.device.vendor_name = "ascend910"
    runtime.attach(gems)
    gems.enable()
    assert companion == []


def test_companion_failure_keeps_the_entry_registered(runtime, monkeypatch):
    import flagos_op.p800_csr_autograd as compat
    def broken():
        raise OSError("probe device lost")
    monkeypatch.setattr(compat, "ensure_installed", broken)
    gems, calls = _p800_fixture(runtime, monkeypatch, ["spmm"])
    runtime.attach(gems)
    gems.enable()
    record = runtime.status()["sparse_autograd_compat"]
    assert record == {"state": "failed", "reason": "OSError: probe device lost", "installed": False}
    assert "_sparse_mm" in calls[0] and runtime.status()["operators"]["_sparse_mm"]["state"] == "offered"

# ---------------------------------------------------------------------------
# thead-ppu-c2 runtime adjustments (issue #87): square autograd companion,
# bool index_add guard, embedding_backward native fallback.
# ---------------------------------------------------------------------------

def thead_gems(runtime, monkeypatch, profile="thead-ppu-c2", version="5.4.0"):
    """A FlagGems stand-in carrying the square/index_add/embedding families."""
    import torch

    calls = []

    def gelu(x):
        return "gelu"

    def square(x):
        return x * x

    def square_out(x, *, out=None):
        return "out"

    def square_(x):
        return "inplace"

    def index_add(inp, dim, index, src, alpha=1):
        calls.append(("index_add", inp, dim, index, src, alpha))
        return "index_add"

    def index_add_(inp, dim, index, src, alpha=1):
        calls.append(("index_add_", inp, dim, index, src, alpha))
        return "index_add_"

    def embedding_backward(grad, indices, num_weights, padding_idx, scale_grad_by_freq, sparse):
        return "embedding_backward"

    config = [("gelu", gelu), ("square", square), ("square.out", square_out),
              ("square_", square_), ("index_add", index_add), ("index_add_", index_add_),
              ("embedding_backward", embedding_backward)]
    monkeypatch.setitem(sys.modules, "test_adapters", SimpleNamespace(make=lambda entry: lambda x: x))
    manifest = {"profiles": [{"name": profile, "flag_gems": version, "torch": torch.__version__,
                              "vendor_names": ["testvendor"]}], "entries": [
        {"operator": "gelu", "schema": "gelu", "profile": profile, "adapter": "test_adapters:make"}]}
    monkeypatch.setattr(runtime, "_manifest", lambda: manifest)
    registrations = []

    def registrar(cfg, **kwargs):
        registrations.append((cfg, kwargs))
        return SimpleNamespace(config=cfg, kwargs=kwargs)

    lib = SimpleNamespace(impl=lambda op, fn, key: None)

    def enable(lib=lib, unused=None, registrar=registrar):
        return registrar(config, user_exclude_ops=unused or [], lib=lib)

    def only_enable(lib=lib, include=None, registrar=registrar):
        return registrar(config, user_include_ops=include or [], lib=lib,
                         full_config_by_func={"gelu": [config[0]], "square": [config[1]],
                                              "index_add": [config[4]], "index_add_": [config[5]]})

    gems = SimpleNamespace(__version__=version, runtime=SimpleNamespace(
        device=SimpleNamespace(name="cuda", vendor_name="testvendor")),
        enable=enable, only_enable=only_enable)
    return gems, registrations, config, lib, calls


def test_theadsquare_companion_keeps_host_kernel_and_adds_input_gradient(runtime, monkeypatch):
    import torch

    gems, calls, config, _, _ = thead_gems(runtime, monkeypatch)
    runtime.attach(gems)
    gems.enable()
    merged, _ = calls[-1]
    # embedding_backward is dropped for the native fallback; the rest keep order.
    assert [item[0] for item in merged] == ["gelu", "square", "square.out", "square_",
                                            "index_add", "index_add_"]
    companion = merged[1][1]
    assert companion is not config[1][1]
    assert merged[2][1] is config[2][1] and merged[3][1] is config[3][1]
    assert companion._flagos_registration == "paired"
    record = runtime.status()["autograd_companions"]["square"]
    assert (record["upstream"], record["state"], record["registered_keys"]) == ("square", "pending", [])
    assert "square" not in runtime.status()["operators"]
    assert runtime.status()["native_fallbacks"] == ["embedding_backward"]
    json.dumps(runtime.status())
    value = torch.randn(4, 5, requires_grad=True)
    output = companion(value)
    torch.testing.assert_close(output, value.detach() * value.detach())
    (gradient,) = torch.autograd.grad(output.mean(), value)
    torch.testing.assert_close(gradient, 2 * value.detach() / value.numel())
    plain = torch.randn(4, 5)
    assert companion(plain).grad_fn is None
    with torch.no_grad():
        assert companion(value).grad_fn is None


def test_thead_square_companion_only_for_listed_profiles(runtime, monkeypatch):
    gems, calls, config, _, _ = thead_gems(runtime, monkeypatch, profile="test")
    runtime.attach(gems)
    gems.enable()
    merged = calls[-1][0]
    assert [item[0] for item in merged] == [item[0] for item in config]
    assert [item[1:] for item in merged[1:]] == [item[1:] for item in config[1:]]
    assert runtime.status()["autograd_companions"] == {}
    assert runtime.status()["native_fallbacks"] == []


def test_thead_square_companion_follows_include_and_exclude(runtime, monkeypatch):
    gems, calls, config, _, _ = thead_gems(runtime, monkeypatch)
    runtime.attach(gems)
    gems.enable(unused=["square"])
    merged, _ = calls[-1]
    assert merged[1][1] is config[1][1]
    assert runtime.status()["autograd_companions"] == {}
    gems.only_enable(include=["square"])
    merged, kwargs = calls[-1]
    assert kwargs["full_config_by_func"]["square"] == [merged[1]]
    assert merged[1][1] is not config[1][1]
    assert merged[2][1] is config[2][1]
    gems.only_enable(include=["gelu"])
    merged, _ = calls[-1]
    assert merged[1][1] is config[1][1]
    assert runtime.status()["autograd_companions"] == {}
    # embedding_backward stays native in every mode, include lists cannot
    # resurrect a host kernel that is broken on this stack.
    for call in calls[1:]:
        assert all(item[0] != "embedding_backward" for item in call[0])
    assert runtime.status()["native_fallbacks"] == ["embedding_backward"]


def test_thead_bool_index_add_guard_routes_bool_and_keeps_other_dtypes(runtime, monkeypatch):
    import torch

    gems, calls, config, _, host_calls = thead_gems(runtime, monkeypatch)
    runtime.attach(gems)
    gems.enable()
    merged, _ = calls[-1]
    for position in (4, 5):
        assert merged[position][1] is not config[position][1]
    assert not hasattr(merged[4][1], "_flagos_registration")
    inp = torch.tensor([True, False, True])
    index = torch.tensor([0, 0, 2])
    src = torch.tensor([True, True, False])
    # repeated indices accumulate OR, out-of-place leaves the input untouched.
    result = merged[4][1](inp, 0, index, src)
    assert result.dtype == torch.bool
    assert result.tolist() == [True, False, True]
    assert inp.tolist() == [True, False, True]
    assert host_calls == []
    # alpha=-1 keeps True (no negation), in-place writes through the same object.
    in_place = torch.tensor([True, False, False, False])
    out = merged[5][1](in_place, 0, torch.arange(4),
                       torch.tensor([False, True, False, False]), alpha=-1)
    assert out is in_place
    assert in_place.tolist() == [True, True, False, False]
    assert host_calls == []
    # non-bool inputs take the upstream path unchanged.
    assert merged[4][1](torch.zeros(3), 0, index, torch.ones(3)) == "index_add"
    assert merged[5][1](torch.zeros(3), 0, index, torch.ones(3)) == "index_add_"
    assert [c[0] for c in host_calls] == ["index_add", "index_add_"]
    # dtype mismatches reproduce the native message verbatim.
    with pytest.raises(RuntimeError, match=r"self \(Bool\) and source \(Float\)"):
        merged[4][1](torch.zeros(3, dtype=torch.bool), 0, index, torch.ones(3))
    with pytest.raises(RuntimeError, match=r"self \(Int\) and source \(Bool\)"):
        merged[4][1](torch.zeros(3, dtype=torch.int32), 0, index, src)


def test_thead_bool_index_add_guard_only_for_listed_profiles(runtime, monkeypatch):
    gems, calls, config, _, _ = thead_gems(runtime, monkeypatch, profile="test")
    runtime.attach(gems)
    gems.enable()
    merged = calls[-1][0]
    assert merged[4][1] is config[4][1] and merged[5][1] is config[5][1]


def test_thead_native_fallback_drops_broken_host_entry(runtime, monkeypatch):
    gems, calls, config, _, _ = thead_gems(runtime, monkeypatch)
    runtime.attach(gems)
    gems.enable()
    merged, _ = calls[-1]
    assert all(item[0] != "embedding_backward" for item in merged)
    assert runtime.status()["native_fallbacks"] == ["embedding_backward"]
    assert "embedding_backward" not in runtime.status()["operators"]
    # a repeated enable resets and re-records; the drop is idempotent.
    gems.enable()
    assert [item[0] for item in calls[-1][0]] == [item[0] for item in merged]
    assert all(item[0] != "embedding_backward" for item in calls[-1][0])
    assert runtime.status()["native_fallbacks"] == ["embedding_backward"]
    json.dumps(runtime.status())


def test_thead_native_fallback_only_for_listed_profiles(runtime, monkeypatch):
    gems, calls, config, _, _ = thead_gems(runtime, monkeypatch, profile="test")
    runtime.attach(gems)
    gems.enable()
    merged = calls[-1][0]
    assert [item[0] for item in merged] == [item[0] for item in config]
    assert merged[6][1] is config[6][1]
    assert runtime.status()["native_fallbacks"] == []


def test_thead_companion_registers_on_backend_and_autograd_keys(runtime, monkeypatch):
    gems, _, _, _, _ = thead_gems(runtime, monkeypatch)
    registered = []
    lib = SimpleNamespace(impl=lambda op, fn, key: registered.append((op, key)))

    def registrar(cfg, **kwargs):
        for op, fn, *rest in cfg:
            kwargs["lib"].impl(op, fn, "CUDA")

    runtime.attach(gems)
    gems.enable(lib=lib, registrar=registrar)
    assert [key for op, key in registered if op == "square"] == ["AutogradCUDA", "CUDA"]
    assert [key for op, key in registered if op == "index_add"] == ["CUDA"]
    assert [key for op, key in registered if op == "index_add_"] == ["CUDA"]
    assert [key for op, key in registered if op == "gelu"] == ["CUDA"]
    record = runtime.status()["autograd_companions"]["square"]
    assert (record["state"], record["registered_keys"]) == ("offered", ["AutogradCUDA", "CUDA"])
    registered.clear()

    def include_registrar(cfg, **kwargs):
        for op, fn, *rest in kwargs["full_config_by_func"]["square"]:
            kwargs["lib"].impl(op, fn, "CUDA")

    gems.only_enable(lib=lib, include=["square"], registrar=include_registrar)
    assert registered == [("square", "AutogradCUDA"), ("square", "CUDA")]


def test_thead_companion_reports_registration_failure(runtime, monkeypatch):
    gems, _, _, _, _ = thead_gems(runtime, monkeypatch)

    def impl(op, fn, key):
        if op == "square":
            raise RuntimeError("no autograd key")

    lib = SimpleNamespace(impl=impl)

    def registrar(cfg, **kwargs):
        for op, fn, *rest in cfg:
            kwargs["lib"].impl(op, fn, "CUDA")

    runtime.attach(gems)
    with pytest.raises(RuntimeError, match="no autograd key"):
        gems.enable(lib=lib, registrar=registrar)
    record = runtime.status()["autograd_companions"]["square"]
    assert record["state"] == "registration_failed"
    assert "no autograd key" in record["reason"]
