#!/usr/bin/env python3
"""Run installed-wheel checks in an explicitly disposable interpreter."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import traceback
import zipfile

# Kept as a compatibility default for callers that import the checker. main()
# replaces it from the bundled release metadata before validating a wheel.
WHEEL = "flagos_op-0.17.0rc3-py3-none-any.whl"
MARK = "FLAGOS_INSTALL_CHECK="
WRONG_PROFILE = {
    "ascend910": "thead-ppu-c2",
    "thead-ppu-c2": "ascend910",
    "p800-kunlunxin-gems5": "p800-kunlunxin",
    "p800-kunlunxin": "p800-kunlunxin-gems5",
}


def qualification_args(qual, wheel, result):
    # The verified offline checker imports its sibling verify_installed.py.
    return [
        "-c",
        'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module("check_qualification",run_name="__main__",alter_sys=True)',
        str(qual),
        "--wheel",
        str(wheel),
        str(result),
    ]


PREFLIGHT = r"""
import hashlib, importlib.util, json, os, sys, sysconfig
from importlib import metadata
from pathlib import Path
if sys.flags.optimize:
    raise RuntimeError('Optimized Python is unsupported for validation')
if importlib.util.find_spec('flagos_op') is not None:
    raise RuntimeError('flagos_op already exists; use a clean disposable environment')
try:
    metadata.distribution('flagos-op')
except metadata.PackageNotFoundError:
    pass
else:
    raise RuntimeError('flagos-op distribution already exists')
profile = json.loads(sys.argv[1])
schemas = json.loads(sys.argv[2])
import torch
if profile['vendor_names'] == ['ascend']:
    import torch_npu
elif 'kunlunxin' in profile['vendor_names']:
    import torch_xmlir
import flag_gems
for name, module in [('torch', torch), ('flag_gems', flag_gems)]:
    versions = [str(getattr(module, '__version__', 'unknown'))]
    try: versions.append(metadata.version(name))
    except metadata.PackageNotFoundError: pass
    if profile[name] not in versions:
        raise RuntimeError(f'{name} does not match pinned version: {versions}')
identity = flag_gems.runtime.device
if str(identity.vendor_name).lower() not in profile['vendor_names']:
    raise RuntimeError('Wrong hardware vendor')
name = str(identity.name).lower()
if name not in profile['device_names']:
    raise RuntimeError('Wrong device type')
api = getattr(torch, name)
if not api.is_available(): raise RuntimeError('Accelerator unavailable')
api.set_device(0)
import zipfile
helper = {}
with zipfile.ZipFile(sys.argv[3]) as archive:
    exec(compile(archive.read('flagos_op/hardware.py'), '<verified-wheel-hardware>', 'exec'), helper)
hardware = helper['detect'](torch, str(identity.vendor_name), name)
if hardware['model_error'] is not None:
    raise RuntimeError('Model identification failed: '+hardware['model_error'])
model = hardware['model_name']
if not any(m.lower() in model.lower() for m in profile['model_names']):
    raise RuntimeError('Wrong accelerator model: '+model)
weight = torch.arange(8, device=name+':0', dtype=torch.float32).reshape(4,2)
ids = torch.tensor([1], device=name+':0')
native = torch.nn.functional.embedding(ids,weight)
api.synchronize()
tables = {s:hashlib.sha256(torch._C._dispatch_dump_table('aten::'+s).encode()).hexdigest() for s in schemas}
print('FLAGOS_INSTALL_CHECK='+json.dumps({'model':model, 'hardware':hardware, 'native':native.cpu().tolist(), 'tables':tables, 'purelib':sysconfig.get_path('purelib')}))
"""

RESTORE = r"""
import hashlib, importlib.util, json, sys
from importlib import metadata
if importlib.util.find_spec('flagos_op') is not None: raise RuntimeError('Package remains after uninstall')
try: metadata.distribution('flagos-op')
except metadata.PackageNotFoundError: pass
else: raise RuntimeError('Distribution remains after uninstall')
if any(getattr(f,'_flagos_op_hook',False) for f in sys.meta_path): raise RuntimeError('Startup hook remains')
profile, before = json.loads(sys.argv[1]), json.loads(sys.argv[2])
import torch
if profile['vendor_names']==['ascend']: import torch_npu
elif 'kunlunxin' in profile['vendor_names']: import torch_xmlir
import flag_gems
name=profile['device_names'][0]
getattr(torch,name).set_device(0)
w=torch.arange(8,device=name+':0',dtype=torch.float32).reshape(4,2)
i=torch.tensor([1],device=name+':0')
native=torch.nn.functional.embedding(i,w)
getattr(torch,name).synchronize()
if native.cpu().tolist()!=before['native']: raise RuntimeError('Native result changed')
tables={s:hashlib.sha256(torch._C._dispatch_dump_table('aten::'+s).encode()).hexdigest() for s in before['tables']}
if tables!=before['tables']: raise RuntimeError('Dispatcher changed after uninstall')
print('FLAGOS_INSTALL_CHECK='+json.dumps({'restored':True}))
"""

TANH = r"""
import json, torch, flag_gems, flagos_op
device=flag_gems.runtime.device.name+':0'
api=getattr(torch,flag_gems.runtime.device.name)
api.set_device(0)
x=torch.tensor([-.75,-.1,0.,.2,1.5],device=device)
with torch.no_grad(): baseline=torch.nn.functional.gelu(x,approximate='tanh')
with flag_gems.use_gems(include=['gelu']):
    before=flagos_op.status()['operators']['gelu']['hits']
    with torch.no_grad(): result=torch.nn.functional.gelu(x,approximate='tanh')
    after=flagos_op.status()['operators']['gelu']['hits']
    if after<=before: raise RuntimeError('No GELU tanh consumer hits')
    torch.testing.assert_close(result,baseline,atol=5e-4,rtol=5e-4)
api.synchronize()
restored=torch.nn.functional.gelu(x,approximate='tanh')
torch.testing.assert_close(restored,baseline,atol=5e-4,rtol=5e-4)
if flagos_op.status()['operators']['gelu']['hits']!=after: raise RuntimeError('Context not restored')
print('FLAGOS_INSTALL_CHECK='+json.dumps({'tanh_hits':after-before,'output_match':True}))
"""


def require(value, message):
    if not value:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", required=True, choices=("ascend910", "thead-ppu-c2",
                                            "p800-kunlunxin", "p800-kunlunxin-gems5")
    )
    parser.add_argument("--qual", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--disposable",
        action="store_true",
        required=True,
        help="Confirm this interpreter belongs to a disposable vendor environment",
    )
    args = parser.parse_args()
    qual, out = args.qual.resolve(), args.out.resolve()
    require(out.is_dir(), "Output directory must already exist")
    summary = out / "installed-summary.json"
    # A private results namespace makes accidental overwrites impossible.
    work = out / "installed-checks"
    work.mkdir(exist_ok=False)
    require(not summary.exists(), "Summary already exists")
    report = {
        "schema_version": 1,
        "profile": args.profile,
        "status": "failed",
        "cases": [],
        "errors": [],
        "cleanup": None,
    }
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "PYTHONPATH",
            "PYTHONHOME",
            "PYTHONUSERBASE",
            "PYTHONOPTIMIZE",
            "PIP_TARGET",
            "PIP_PREFIX",
            "PIP_USER",
            "PIP_CONFIG_FILE",
            "FLAGOS_OP_DISABLE",
        )
    }
    env.update(PYTHONNOUSERSITE="1", PIP_NO_INDEX="1", PIP_NO_DEPS="1", PIP_USER="0")
    installed_here = False
    install_attempted = False
    profile = None
    preflight = None

    def run(name, tail, extra=None, timeout=900):
        path = work / (name + ".json")
        require(not path.exists(), "Step already exists: " + name)
        if name in ("attached", "disabled", "gelu-tanh"):
            # Every isolated process must load the vendor extension before
            # importing FlagGems. A previous preflight process cannot do this.
            extension = ("torch_xmlir" if args.profile.startswith("p800-")
                         else "torch_npu" if args.profile == "ascend910" else None)
            if extension:
                require(tail[0] == "-c", "Expected an inline vendor check")
                tail = ["-c", f"import torch; import {extension}\n" + tail[1], *tail[2:]]
        command = [sys.executable, "-I", *tail]
        proc = subprocess.Popen(
            command,
            cwd=work,
            env={**env, **(extra or {})},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
        data = {
            "name": name,
            "command": command,
            "returncode": proc.returncode,
            "timed_out": timed_out,
            "stdout": stdout,
            "stderr": stderr,
        }
        with path.open("x") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        report["cases"].append(
            {
                "name": name,
                "returncode": proc.returncode,
                "timed_out": timed_out,
                "log": str(path),
            }
        )
        return data

    def success(name, tail, **kw):
        result = run(name, tail, **kw)
        require(
            result["returncode"] == 0 and not result["timed_out"],
            name + " failed; see " + str(work / (name + ".json")),
        )
        return result

    def marker(result):
        lines = [
            s[len(MARK) :] for s in result["stdout"].splitlines() if s.startswith(MARK)
        ]
        require(len(lines) == 1, "Missing structured result")
        return json.loads(lines[0])

    try:
        require(not sys.flags.optimize, "Do not use optimized Python")
        config = json.loads((Path(__file__).resolve().parent / "release-metadata.json").read_text())
        version = config.get("version")
        require(isinstance(version, str) and re.fullmatch(r"0\.17\.0rc\d+", version),
                "Invalid release metadata version")
        global WHEEL
        WHEEL = f"flagos_op-{version}-py3-none-any.whl"
        expected_digest = config["files"][WHEEL]
        require(isinstance(expected_digest, str) and re.fullmatch(r"[0-9a-f]{64}", expected_digest),
                "Invalid wheel metadata digest")
        wheel = qual / WHEEL
        require(
            hashlib.sha256(wheel.read_bytes()).hexdigest() == expected_digest,
            "Wheel SHA256 mismatch",
        )
        with zipfile.ZipFile(wheel) as archive:
            manifest = json.loads(archive.read("flagos_op/manifest.json"))
        profile = next(p for p in manifest["profiles"] if p["name"] == args.profile)
        schemas = [
            e["schema"] for e in manifest["entries"] if e["profile"] == args.profile
        ]
        require(schemas and len(schemas) == len(set(schemas)), "Empty or duplicate profile schemas")
        # Check existing package before touching pip or device state.
        success(
            "clean-environment",
            [
                "-c",
                "import importlib.util; from importlib import metadata;\nif importlib.util.find_spec('flagos_op') is not None: raise RuntimeError('flagos_op already installed')\ntry: metadata.distribution('flagos-op')\nexcept metadata.PackageNotFoundError: pass\nelse: raise RuntimeError('flagos-op distribution already installed')",
            ],
        )
        preflight = marker(
            success(
                "preflight", ["-c", PREFLIGHT, json.dumps(profile), json.dumps(schemas), str(wheel)]
            )
        )
        # Refuse unintentional user-site installation or externally selected destinations.
        success(
            "pip-check",
            ["-m", "pip", "--isolated", "--disable-pip-version-check", "--version"],
        )
        install_attempted = True
        success(
            "install",
            [
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "install",
                "--no-user",
                "--no-index",
                "--no-deps",
                "--prefix",
                sys.prefix,
                str(wheel),
            ],
        )
        installed_here = True
        success(
            "attached",
            [
                "-c",
                "import flag_gems,flagos_op,sysconfig; from pathlib import Path; s=flagos_op.status(); print(s);\nif not Path(flagos_op.__file__).resolve().is_relative_to(Path(sysconfig.get_path('purelib')).resolve()): raise RuntimeError('Installed outside selected interpreter')\nif not s['attached'] or s['operators']: raise RuntimeError('Integration not attached or registered early')",
            ],
        )
        result = work / (args.profile + ".json")
        positive = run(
            "verify",
            [
                str(qual / "verify_installed.py"),
                "--wheel",
                str(wheel),
                "--profile",
                args.profile,
                "--device",
                "0",
                "--output",
                str(result),
            ],
            timeout=7200,
        )
        require(
            positive["returncode"] == 0,
            "Installed verification failed; preserve original result",
        )
        require(result.is_file(), "Positive JSON missing")
        parsed = json.loads(result.read_text())
        require(
            parsed["status"] == "passed"
            and len(parsed["cases"]) == 1 + 4 * len(schemas),
            "Incomplete positive report",
        )
        validation = run("qualification", qualification_args(qual, wheel, result))
        validated = json.loads(validation["stdout"])
        others = {p["name"] for p in manifest["profiles"]} - {args.profile}
        require(
            validation["returncode"] == 1
            and validated["validated"] == [args.profile]
            and validated["errors"] == []
            and set(validated["missing"]) == others,
            "Unexpected single-profile validation result",
        )
        bad = work / (args.profile + ".bad.json")
        parsed["wheel_sha256"] = "0" * 64
        with bad.open("x") as f:
            json.dump(parsed, f)
        rejected = run("reject-bad-hash", qualification_args(qual, wheel, bad))
        rejected_json = json.loads(rejected["stdout"])
        require(
            rejected["returncode"] == 1
            and any("Wrong wheel SHA256" in e for e in rejected_json["errors"])
            and not rejected_json["validated"],
            "Unexpected bad-hash rejection",
        )
        wrong = WRONG_PROFILE[args.profile]
        negative = work / (args.profile + ".wrong-profile.json")
        rejected = run(
            "reject-wrong-profile",
            [
                str(qual / "verify_installed.py"),
                "--wheel",
                str(wheel),
                "--profile",
                wrong,
                "--device",
                "0",
                "--output",
                str(negative),
            ],
        )
        wrong_report = json.loads(negative.read_text())
        require(
            rejected["returncode"] == 1
            and wrong_report["status"] == "failed"
            and any(
                "Detected stack does not match requested candidate profile" in e
                for e in wrong_report["errors"]
            ),
            "Unexpected wrong-profile rejection",
        )
        success(
            "disabled",
            [
                "-c",
                "import flag_gems,flagos_op;\nif flagos_op.status()['attached']: raise RuntimeError('Disable did not detach integration')",
            ],
            extra={"FLAGOS_OP_DISABLE": "1"},
        )
        if "gelu" in schemas:
            marker(success("gelu-tanh", ["-c", TANH]))
        report["status"] = "passed"
    except Exception:
        report["errors"].append(traceback.format_exc())
    finally:
        # Only remove the package installed by this invocation. A pre-existing
        # package fails above before install_attempted becomes true.
        if install_attempted:
            try:
                if not installed_here:
                    result = run(
                        "check-partial-install",
                        [
                            "-c",
                            "import importlib.util; from importlib import metadata; found=importlib.util.find_spec('flagos_op') is not None\ntry: metadata.distribution('flagos-op'); found=True\nexcept metadata.PackageNotFoundError: pass\nraise SystemExit(0 if found else 3)",
                        ],
                    )
                    installed_here = result["returncode"] == 0
                if installed_here:
                    success(
                        "uninstall",
                        [
                            "-m",
                            "pip",
                            "--isolated",
                            "--disable-pip-version-check",
                            "uninstall",
                            "-y",
                            "flagos-op",
                        ],
                    )
                if preflight is not None:
                    marker(
                        success(
                            "restore",
                            ["-c", RESTORE, json.dumps(profile), json.dumps(preflight)],
                        )
                    )
                report["cleanup"] = "restored"
            except Exception:
                report["cleanup"] = "failed"
                report["status"] = "failed"
                report["errors"].append(traceback.format_exc())
        else:
            report["cleanup"] = "not-installed"
        with summary.open("x") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {
                "status": report["status"],
                "summary": str(summary),
                "cleanup": report["cleanup"],
                "errors": report["errors"],
            }
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
