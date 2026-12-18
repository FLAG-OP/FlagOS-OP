#!/usr/bin/env python3
"""Check a real wheel in a disposable venv, outside the repository.

Run with a Python environment containing CPU-capable torch and pip. No vendor
hardware is tested. Fake FlagGems identity exists only in the temporary venv.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import traceback
import zipfile


FAKE_GEMS = r'''
"""Synthetic FlagGems registrar with real torch Library ownership."""
import json
import os
from types import SimpleNamespace
import torch

profile = json.loads(os.environ["FLAGOS_INSTALL_TEST_PROFILE"])
__version__ = profile["flag_gems"]
# Only simulate identification. Actual tensors and dispatcher remain CPU torch.
torch.__version__ = profile["torch"]
device_name = profile["device_names"][0]
getattr(torch, device_name).get_device_name = lambda *a: str(profile["model_names"][0])
runtime = SimpleNamespace(device=SimpleNamespace(
    vendor_name=profile["vendor_names"][0], name=device_name))

def host_math(*a, **kw):
    raise AssertionError("synthetic host implementation must be replaced")
host_math.__name__ = "_scaled_dot_product_attention_math"
_FULL_CONFIG = [("_scaled_dot_product_attention_math", host_math)]
aten_lib = torch.library.Library("aten", "IMPL")

class Register:
    def __init__(self, config, user_include_ops=None, user_exclude_ops=None,
                 cpp_patched_ops=None, lib=None, full_config_by_func=None):
        self.lib = lib
        self.all_ops = []
        self.all_keys = []
        for item in config:
            schema, fn = item[:2]
            if user_include_ops and schema not in user_include_ops and fn.__name__ not in user_include_ops:
                continue
            if fn.__name__ in (user_exclude_ops or []):
                continue
            if schema in (cpp_patched_ops or []):
                continue
            if len(item) > 2 and not item[2]():
                continue
            lib.impl(schema, fn, "CPU")
            self.all_ops.append(fn.__name__)
            self.all_keys.append(schema)

def enable(lib=aten_lib, unused=None, registrar=Register):
    global current_work_registrar
    current_work_registrar = registrar(_FULL_CONFIG, user_include_ops=[],
        user_exclude_ops=unused or [], cpp_patched_ops=[], lib=lib)

def only_enable(lib=aten_lib, include=None, registrar=Register):
    global current_work_registrar
    if not include:
        return
    current_work_registrar = registrar(_FULL_CONFIG, user_include_ops=include,
        user_exclude_ops=[], cpp_patched_ops=[], lib=lib,
        full_config_by_func={"_scaled_dot_product_attention_math": _FULL_CONFIG})

class use_gems:
    def __init__(self, exclude=None, include=None):
        self.lib = torch.library.Library("aten", "IMPL")
        self.include = include
        self.exclude = exclude
        self.registrar = Register
    def __enter__(self):
        if self.include:
            only_enable(lib=self.lib, include=self.include, registrar=self.registrar)
        else:
            enable(lib=self.lib, unused=self.exclude, registrar=self.registrar)
        return self
    def __exit__(self, *args):
        self.lib._destroy()
'''

CONSUMPTION = r'''
import json, os, sys
assert "torch" not in sys.modules, "startup hook eagerly imported torch"
assert os.environ.get("FLAGOS_EXISTING_SITECUSTOMIZE") == "seen"
import torch
real_torch_version = str(torch.__version__)
torch.set_num_threads(1)
q = torch.tensor([.1,.2,.3,.4,.5,.6,.7,.8], dtype=torch.float32).reshape(1,1,2,4)
k = q.clone() * .7
v = q.clone() * .3
def consume():
    return torch.ops.aten._scaled_dot_product_attention_math(q, k, v)
baseline = consume()
grad_inputs = tuple(x.clone().requires_grad_() for x in (q, k, v))
def training_step():
    out, prob = torch.ops.aten._scaled_dot_product_attention_math(*grad_inputs)
    return torch.autograd.grad(out.sum() + prob.square().sum(), grad_inputs)
reference_grads = training_step()
import flag_gems
import flagos_op
state = flagos_op.status()
assert state["attached"], state
assert state["profile"] == json.loads(os.environ["FLAGOS_INSTALL_TEST_PROFILE"])["name"]
assert not state["operators"], "import registered operators before enable"
mode = os.environ["FLAGOS_INSTALL_TEST_MODE"]
schema = "_scaled_dot_product_attention_math"
def check():
    actual = consume()
    assert len(actual) == 2
    for expected, result in zip(baseline, actual):
        assert result.shape == expected.shape and result.dtype == expected.dtype
        torch.testing.assert_close(result, expected, rtol=5e-5, atol=5e-6)
    for expected, grad in zip(reference_grads, training_step()):
        torch.testing.assert_close(grad, expected, rtol=5e-5, atol=5e-6)
    with torch.inference_mode():
        for expected, result in zip(baseline, consume()):
            torch.testing.assert_close(result, expected, rtol=5e-5, atol=5e-6)
    record = flagos_op.status()["operators"][schema]
    assert record["hits"] == 3 and record["failures"] == 0, record
    assert set(record["registered_keys"]) == {"CPU", "AutogradCPU"}, record
    return record["hits"]
if mode == "context":
    with flag_gems.use_gems(include=[schema]):
        hits = check()
    assert not torch._C._dispatch_has_kernel_for_dispatch_key("aten::"+schema,"CPU")
    assert not torch._C._dispatch_has_kernel_for_dispatch_key("aten::"+schema,"AutogradCPU")
    after = consume()
    for expected, result in zip(baseline, after):
        torch.testing.assert_close(result, expected)
    assert flagos_op.status()["operators"][schema]["hits"] == hits
    assert flagos_op.status()["operators"][schema]["state"] == "context_exited"
elif mode == "only":
    flag_gems.only_enable(include=[schema])
    hits = check()
elif mode == "all":
    # Exclude other profile entries so this CPU integration test never calls
    # hardware-bound kernels. The complete configuration still passes enable.
    manifest = json.loads(__import__('importlib').resources.files('flagos_op').joinpath('manifest.json').read_text())
    exclude = [e.get('function_name', e['operator']) for e in manifest['entries']
               if e['profile'] == state['profile'] and e['schema'] != schema]
    flag_gems.enable(unused=exclude)
    hits = check()
else:
    raise AssertionError(mode)
print(json.dumps({"scope":"synthetic-flaggems-real-cpu-dispatcher", "mode":mode,
    "actual_torch":real_torch_version, "profile":state['profile'], "hits":hits,
    "kernel":"sdpa_math_p800_fast CPU composition", "hardware_validated":False}))
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--all-adapters", action="store_true",
                        help="Load every packaged factory in isolation (requires Triton)")
    args = parser.parse_args(argv)
    wheel = args.wheel.resolve()
    report = {"status": "failed", "scope": "installed-wheel-cpu-integration",
              "hardware_validated": False, "cases": []}
    env = {k: v for k, v in os.environ.items() if k not in {
        "PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PIP_TARGET", "PIP_PREFIX", "PIP_USER",
        "FLAGOS_OP_DISABLE", "FLAGOS_EXISTING_SITECUSTOMIZE"}}
    try:
        report["wheel_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        with zipfile.ZipFile(wheel) as archive:
            manifest_bytes = archive.read("flagos_op/manifest.json")
            manifest = json.loads(manifest_bytes)
        report["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
        compatible = [p for p in manifest["profiles"] if any(
            e["profile"] == p["name"] and e["operator"] == "sdpa_math"
            and e["backend"] == "p800_fast_level" for e in manifest["entries"])]
        if not compatible:
            raise RuntimeError("Wheel has no P800 SDPA CPU-composition entry for integration testing")
        # Prefer the current include-capable 5.x API family.
        profile = next((p for p in compatible if p["flag_gems"].startswith("5.")), compatible[0])
        with tempfile.TemporaryDirectory(prefix="flagos-wheel-install-") as task:
            root = Path(task)
            empty = root / "empty"
            empty.mkdir()
            def run(name, command, extra_env=None):
                result = subprocess.run(command, cwd=empty, env={**env, **(extra_env or {})},
                    text=True, capture_output=True, timeout=180)
                record = {"name": name, "returncode": result.returncode,
                          "stdout": result.stdout[-16000:], "stderr": result.stderr[-16000:]}
                report["cases"].append(record)
                if result.returncode:
                    raise RuntimeError(name + " failed: " + result.stderr[-4000:] + result.stdout[-2000:])
                return result.stdout
            run("create-venv", [sys.executable, "-I", "-m", "venv", "--system-site-packages", str(root / "venv")])
            python = str(root / "venv/bin/python")
            def check(name, source, extra_env=None):
                return run(name, [python, "-I", "-c", source], extra_env)
            purelib = Path(check("locate-site-packages", "import sysconfig; print(sysconfig.get_path('purelib'))").strip())
            # A nested venv's system-site-packages refers to the base Python,
            # not the invoking venv. Expose only the caller's dependency paths
            # inside this disposable environment, without installing anything.
            dependency_paths = sorted({sysconfig.get_path("purelib"), sysconfig.get_path("platlib")})
            (purelib / "_flagos_build_dependencies.pth").write_text("\n".join(dependency_paths) + "\n")
            check("clean-start", "import importlib.util; assert importlib.util.find_spec('flagos_op') is None, 'Parent environment already has flagos_op; uninstall it first'; assert importlib.util.find_spec('torch') is not None, 'Invoke from a torch-capable environment'")
            sitecustomize = purelib / "sitecustomize.py"
            sentinel_content = "import os\nos.environ['FLAGOS_EXISTING_SITECUSTOMIZE'] = 'seen'\n"
            sitecustomize.write_text(sentinel_content)
            run("install-wheel", [python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
                "install", "--no-index", "--no-deps", str(wheel)])
            check("startup-lazy-coexistence", "import sys,os; assert 'torch' not in sys.modules; assert 'flag_gems' not in sys.modules; assert os.environ.get('FLAGOS_EXISTING_SITECUSTOMIZE')=='seen'; assert sum(bool(getattr(f,'_flagos_op_hook',False)) for f in sys.meta_path)==1")
            check("explicit-disable-startup", "import sys,os; assert 'torch' not in sys.modules; assert not any(getattr(f,'_flagos_op_hook',False) for f in sys.meta_path); assert os.environ.get('FLAGOS_EXISTING_SITECUSTOMIZE')=='seen'", {"FLAGOS_OP_DISABLE":"1"})
            integrity = r'''
import hashlib, importlib.util, json, os, pathlib, sysconfig, zipfile
spec=importlib.util.find_spec('flagos_op')
root=pathlib.Path(spec.origin).resolve().parent.parent
assert root == pathlib.Path(sysconfig.get_path('purelib')).resolve(), root
with zipfile.ZipFile(os.environ['FLAGOS_INSTALL_TEST_WHEEL']) as z:
    count=0
    for name in z.namelist():
        if name.endswith('/'): continue
        if name.startswith('flagos_op/'): target=root/name
        elif name.endswith('.pth'): target=root/pathlib.Path(name).name
        else: continue
        assert target.read_bytes()==z.read(name), name
        count+=1
    expected=hashlib.sha256(z.read('flagos_op/manifest.json')).hexdigest()
    actual=hashlib.sha256((root/'flagos_op/manifest.json').read_bytes()).hexdigest()
    assert expected==actual
print(json.dumps({'files_verified':count,'manifest_sha256':actual,'installed_root':str(root)}))
'''
            check("installed-byte-integrity", integrity, {"FLAGOS_INSTALL_TEST_WHEEL":str(wheel)})
            if args.all_adapters:
                check("isolated-adapter-imports", r'''
import importlib, json
from importlib.resources import files
manifest = json.loads(files("flagos_op").joinpath("manifest.json").read_text())
for entry in manifest["entries"]:
    name, function = entry["adapter"].split(":")
    factory = getattr(importlib.import_module(name), function)
    assert callable(factory(entry)), entry
print(json.dumps({"loaded": len(manifest["entries"]), "hardware_validated": False}))
''')
            fake_dir = purelib / "flag_gems"
            fake_dir.mkdir()
            (fake_dir / "__init__.py").write_text(FAKE_GEMS)
            fixture_env = {"FLAGOS_INSTALL_TEST_PROFILE":json.dumps(profile)}
            check("disabled-import-no-registration", r'''
import sys
assert 'torch' not in sys.modules
import flag_gems, flagos_op, torch
assert not flagos_op.status()['attached']
assert not getattr(flag_gems, '_flagos_op_attached', False)
assert not torch._C._dispatch_has_kernel_for_dispatch_key('aten::_scaled_dot_product_attention_math','CPU')
q=torch.tensor([.1,.2,.3,.4], dtype=torch.float32).reshape(1,1,1,4)
output, probabilities=torch.ops.aten._scaled_dot_product_attention_math(q,q,q)
torch.testing.assert_close(output,q)
torch.testing.assert_close(probabilities,torch.ones((1,1,1,1)))
assert not flagos_op.status()['operators']
''', {**fixture_env, "FLAGOS_OP_DISABLE":"1"})
            for mode in ("only", "context", "all"):
                check("real-cpu-consumption-"+mode, CONSUMPTION,
                      {**fixture_env, "FLAGOS_INSTALL_TEST_MODE":mode})
            run("uninstall-wheel", [python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
                                    "uninstall", "-y", "flagos-op"])
            check("uninstall-restores-startup", "import sys,os,importlib.util; assert importlib.util.find_spec('flagos_op') is None; assert not any(getattr(f,'_flagos_op_hook',False) for f in sys.meta_path); assert os.environ.get('FLAGOS_EXISTING_SITECUSTOMIZE')=='seen'; assert 'torch' not in sys.modules; import torch; assert not torch._C._dispatch_has_kernel_for_dispatch_key('aten::_scaled_dot_product_attention_math','CPU')")
            assert sitecustomize.read_text() == sentinel_content, "Existing sitecustomize was modified"
        report["status"] = "passed"
    except Exception:
        report["error"] = traceback.format_exc()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
