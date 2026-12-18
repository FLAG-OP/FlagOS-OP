#!/usr/bin/env python3
"""Inventory source tests or run one device profile in an isolated source copy.

python scripts/check_platform_source.py --family ascend --output /tmp/ascend-plan.json
python scripts/check_platform_source.py --family ascend --profile ascend910 --run --output /tmp/ascend-source.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("kernel", "op", "framework")
MODELS = {"ascend": ("910_9382", "910C"), "thead": ("810E",), "kunlunxin": ("P800",),
          "cambricon": ("MLU590",), "biren": ("166",), "enflame": ("GCU",)}


def read(path):
    return yaml.safe_load(path.read_text())


def inventory(root, family):
    cat = read(root / "ops/catalog.yaml")
    if family not in cat["platform_families"]:
        raise ValueError(f"unknown family {family}")
    cells = []
    operators = []
    for op in cat["operators"]:
        records = op.get("platforms", {}).get(family, {}).get("evidence", [])
        if not records:
            continue
        operators.append(op["name"])
        for evidence in records:
            for level in LEVELS:
                path = root / "ops" / op["directory"] / "test" / f"{level}_level.py"
                source = path.read_text() if path.is_file() else ""
                runnable = bool(source) and any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                                                and n.name == "run" for n in ast.parse(source).body)
                cells.append({"operator": op["name"], "profile": evidence["profile"],
                              "level": level, "source": str(path.relative_to(root)),
                              "sha256": hashlib.sha256(source.encode()).hexdigest() if source else None,
                              "historical_evidence": evidence, "runnable": runnable,
                              "status": "planned" if runnable else "unavailable",
                              "reason": None if runnable else "no run(profile) test entry",
                              "scope": "source-test-not-installed-wheel-not-engine-c2"})
    return {"schema_version": 1, "kind": "platform-source-regression", "family": family,
            "scope": "source-test-not-installed-wheel-not-engine-c2",
            "operators": operators, "operator_count": len(operators),
            "repository_operator_count": len(cat["operators"]), "cases": cells,
            "status": "planned", "errors": []}


def hit_count(value):
    """Only documented result counters count as injection evidence."""
    keys = {"intercepted", "intercepted_calls", "hits", "a1_calls", "call_count", "intercepts", "calls",
            "injected_calls", "linear_calls", "layer_norm_calls", "native_layer_norm_calls",
            "gelu_calls", "matmul_calls", "softmax_calls", "_softmax_calls", "spmm_calls"}
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in keys and isinstance(item, (int, float)) and not isinstance(item, bool):
                found.append(item)
            elif isinstance(item, (dict, list)):
                found.extend(hit_count(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(hit_count(item))
    return found


def judge(result, level, evidence_level):
    if not isinstance(result, dict) or result.get("ok") is not True:
        return "failed", "test did not return an explicit ok=true metrics object"
    if any(result.get(key) for key in ("skipped", "skip", "unavailable")):
        return "skipped", "source test reported a skipped or unavailable path"
    if level == "kernel":
        if not any(k in result for k in ("max_err", "max_rel_err", "checks", "cases", "sentinel")):
            return "insufficient_evidence", "source returned ok without numerical or executed-check metrics"
        return "passed", "source kernel assertions completed"
    if evidence_level == "C0":
        return "semantic_only", "C0 experiment is not registered injection coverage"
    if not hit_count(result) or max(hit_count(result)) <= 0:
        return "insufficient_evidence", "source returned ok but no positive injection counter"
    return "passed", "source assertions and positive injection counter completed"


def probe(root, family, profile):
    config = read(root / "configs/devices" / f"{profile}.yaml")
    if config.get("vendor") != family:
        raise RuntimeError("profile vendor does not match requested family")
    lock = read(root / "configs/env" / f"{profile}.lock.yaml")
    import torch
    module = config.get("auto_detect", {}).get("module")
    if module and module not in ("torch_cuda_vendor_probe", "flagtree"):
        importlib.import_module(module)
    target_device = config["device"]["torch_device"]
    api = getattr(torch, target_device.split(":")[0])
    if not api.is_available():
        raise RuntimeError("requested accelerator is unavailable")
    index = int(target_device.split(":")[1]) if ":" in target_device else 0
    if hasattr(api, "set_device"):
        api.set_device(index)
    model = str(api.get_device_name(index))
    identity = {}
    if family == "kunlunxin" and model == "GPU":
        import runpy
        hardware = runpy.run_path(str(ROOT / "src/flagos_op/hardware.py"))
        detected = hardware["detect"](torch, family, target_device.split(":")[0])
        if (detected["model_error"] or not hardware["valid_evidence"](detected)
                or detected.get("model_evidence", {}).get("logical_device") != index):
            raise RuntimeError(f"Cannot confirm P800 inventory: {detected['model_error']}")
        model = detected["model_name"]
        identity["model_evidence"] = detected["model_evidence"]
    if not any(token.lower() in model.lower() for token in MODELS[family]):
        raise RuntimeError(f"unexpected accelerator model {model!r} for {family}")
    versions = {"torch": str(torch.__version__)}
    for name in ("torch", "flag_gems"):
        expected = lock.get("packages", {}).get(name)
        if expected is None:
            continue
        mod = torch if name == "torch" else importlib.import_module(name)
        versions[name] = str(getattr(mod, "__version__", "unknown"))
        from importlib import metadata
        try:
            package_version = metadata.version(name)
        except metadata.PackageNotFoundError:
            package_version = None
        versions[name + "_distribution"] = package_version
        if str(expected) not in (versions[name], package_version):
            raise RuntimeError(f"{name} version {versions[name]} != locked {expected}")
    if "flag_gems" in versions:
        gems = importlib.import_module("flag_gems")
        vendor = getattr(gems.runtime.device, "vendor_name", None)
        if vendor != family:
            raise RuntimeError(f"FlagGems vendor {vendor!r} != {family!r}")
    return {"profile": profile, "device": target_device, "model": model,
            "versions": versions, "family": family, **identity}


def worker(payload):
    root = Path(payload["root"])
    sys.path.insert(0, str(root))
    if payload.get("probe"):
        return probe(root, payload["family"], payload["profile"])
    path = root / payload["source"]
    sys.path.insert(0, str(path.parents[1]))
    from common.device import load_profile
    selected = load_profile(payload["profile"])
    if payload.get("family") == "kunlunxin":
        # The hardware probe ran in a separate process.
        import torch
        import torch_xmlir
        torch.cuda.set_device(selected.torch_device)
    local = path.parents[1] / "_profile.py"
    if local.is_file():
        profile_spec = importlib.util.spec_from_file_location("_profile", local)
        profile_module = importlib.util.module_from_spec(profile_spec)
        sys.modules["_profile"] = profile_module
        profile_spec.loader.exec_module(profile_module)
        aliases = {"ascend910-c2-vllm": "ascend910", "thead-ppu-c2": "thead-ppu",
                   "p800-kunlunxin-gems5": "p800-kunlunxin", "mlu590": "cambricon"}
        # Legacy local shims select implementations by family/base name. Preserve
        # their extra fields while taking the device index from the chosen lock.
        local_profile = profile_module.load_profile(aliases.get(payload["profile"], payload["profile"]))
        if local_profile.vendor != selected.vendor:
            raise RuntimeError("operator local profile silently selected another vendor")
        local_profile.torch_device = selected.torch_device
        selected = local_profile
    spec = importlib.util.spec_from_file_location("platform_source_case", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run(selected)
    if isinstance(result, dict):
        result["source_profile"] = getattr(selected, "name", payload["profile"])
        result["selected_environment"] = payload["profile"]
    return result


def launch(payload, directory, timeout):
    result = Path(directory) / "worker-result.json"
    result.unlink(missing_ok=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["FLAGOS_OP_DISABLE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                             "--worker", json.dumps(payload), "--worker-output", str(result)],
                            cwd=payload["root"], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
    data = json.loads(result.read_text()) if result.is_file() else {}
    return {"returncode": proc.returncode, "timed_out": timed_out,
            "stdout": stdout, "stderr": stderr, **data}


def select_device(sandbox, profile, index):
    if index is None:
        return
    if index < 0:
        raise ValueError("Use a non-negative visible device index")
    path = sandbox / "configs/devices" / f"{profile}.yaml"
    data = read(path)
    device = data["device"]["torch_device"].split(":")[0]
    data["device"]["torch_device"] = f"{device}:{index}"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))


def execute(report, root, profile, timeout, output, device=None):
    profiles = {c["profile"] for c in report["cases"]}
    if profile not in profiles:
        raise ValueError("profile has no registered source operators for this family")
    with tempfile.TemporaryDirectory(prefix="flagos-source-regression-") as work:
        sandbox = Path(work) / "source"
        sandbox.mkdir()
        # Hard-coded ROOT paths in legacy tests now resolve to this private copy.
        for name in ("ops", "common", "configs", "probes", "examples", "golden", "tests", "scripts"):
            shutil.copytree(root / name, sandbox / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "results", ".pytest_cache"))
        select_device(sandbox, profile, device)
        payload = {"root": str(sandbox), "profile": profile, "family": report["family"]}
        check = launch({**payload, "probe": True}, work, timeout)
        report["environment"] = check
        blocked = check["returncode"] != 0 or "result" not in check
        for index, case in enumerate(report["cases"]):
            if case["profile"] != profile:
                case.update(status="not_selected", reason="different software environment; run that profile separately")
                continue
            if blocked:
                case.update(status="blocked", reason="device identity or exact locked environment check failed")
                continue
            if not case["runnable"]:
                continue
            outcome = launch({**payload, "source": case["source"]}, work, timeout)
            log = output.parent / (output.stem + f"-case-{index:03d}.json")
            with log.open("x") as file:
                json.dump(outcome, file, indent=2, default=str, allow_nan=False)
            case["execution_log"] = str(log)
            case["returncode"] = outcome["returncode"]
            case["metrics"] = outcome.get("result")
            if outcome["returncode"] != 0:
                case.update(status="failed", reason="timeout" if outcome["timed_out"] else outcome.get("error", "worker failed"))
            else:
                case["status"], case["reason"] = judge(outcome.get("result"), case["level"], case["historical_evidence"]["level"])
    selected = [c for c in report["cases"] if c["profile"] == profile]
    report["status"] = "passed" if selected and all(c["status"] in ("passed", "semantic_only") for c in selected) else "failed"
    report["selected_profile"] = profile
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", choices=tuple(MODELS))
    ap.add_argument("--profile")
    ap.add_argument("--device", type=int, help="Visible device index for this run only")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        try:
            data = {"result": worker(json.loads(args.worker))}
            code = 0
        except BaseException:
            data = {"error": traceback.format_exc()}
            code = 1
        args.worker_output.write_text(json.dumps(data, default=str, allow_nan=False))
        return code
    if not args.family or not args.output or (args.run and not args.profile):
        ap.error("--family and --output required; --run also requires --profile")
    if args.output.exists() or list(args.output.parent.glob(args.output.stem + "-case-*.json")):
        ap.error("output or associated case logs exist; choose a new output path")
    report = inventory(ROOT, args.family)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.run:
        try:
            report = execute(report, ROOT, args.profile, args.timeout, args.output, args.device)
        except Exception:
            report["status"] = "failed"
            report["errors"].append(traceback.format_exc())
    with args.output.open("x") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({"output": str(args.output), "status": report["status"],
                      "operators": report["operator_count"], "cases": len(report["cases"])}))
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
