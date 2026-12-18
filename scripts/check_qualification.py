#!/usr/bin/env python3
"""Validate returned installation reports against the exact candidate wheel."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from zipfile import ZipFile

if __package__:
    from .verify_installed import compare_outputs
else:
    from verify_installed import compare_outputs


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_wheel(wheel):
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    with ZipFile(wheel) as archive:
        manifest = json.loads(archive.read("flagos_op/manifest.json"))
        files = [n for n in archive.namelist() if ".dist-info/" not in n]
        hashes = {**manifest["runtime"], **manifest["sources"]}
        expected_files = {"flagos_op/" + name for name in hashes}
        expected_files.update({"flagos_op/manifest.json", "flagos_op.pth"})
        require(len(files) == len(set(files)) and set(files) == expected_files,
                "Missing, duplicate or unexpected runtime file")
        require(hashlib.sha256(archive.read("flagos_op.pth")).hexdigest()
                == manifest["bootstrap_sha256"], "Startup hook differs from manifest")
        for name, expected in hashes.items():
            actual = hashlib.sha256(archive.read(f"flagos_op/{name}")).hexdigest()
            require(actual == expected, f"Runtime file differs from manifest: {name}")
    return manifest, digest, len(files)


def _tensor(value):
    if isinstance(value, list):
        return bool(value) and all(_tensor(v) for v in value)
    if not isinstance(value, dict):
        return False
    shape, numbers = value.get("shape"), value.get("values")
    return (isinstance(shape, list) and all(type(x) is int and x > 0 for x in shape)
            and isinstance(numbers, list) and len(numbers) == math.prod(shape)
            and bool(value.get("dtype")) and all(type(x) in (int, float)
            and math.isfinite(x) for x in numbers))


def _output(value, schema):
    if schema == "_efficient_attention_forward":
        meta = {"shape": [], "dtype": "torch.int64", "values": [],
                "scope": "dropout-zero-metadata"}
        return (isinstance(value, list) and len(value) == 6 and _tensor(value[0])
                and _tensor(value[1]) and value[2:4] == [meta, meta]
                and value[4:] == [4, 4])
    if schema == "detach":
        return (isinstance(value, list) and len(value) == 3 and _tensor(value[0])
                and value[1] is True and value[2] is False)
    if schema in ("empty_like", "empty_strided"):
        return (isinstance(value, list) and len(value) == 2 and _tensor(value[0])
                and value[1] == ([7, 1] if schema == "empty_strided" else [1, 8]))
    return _tensor(value)


def _measurement(case, schema):
    m = case["outputs"][schema]
    require(_output(m["output"], schema) and _tensor(m["consumer_output"]),
            f"{schema}: missing, malformed or nonfinite output")
    require(re.fullmatch(r"[0-9a-f]{64}", m["input_sha256"]), f"{schema}: invalid input hash")
    samples = m["samples_ms"]
    require(len(samples) == m["iterations"] == 5 and all(
        type(x) in (float, int) and math.isfinite(x) and x > 0 for x in samples)
        and m["median_ms"] == statistics.median(samples), f"{schema}: invalid timing")
    return m


def _identity(diagnostic, stack):
    try:
        from .hardware import valid_evidence
    except ImportError:
        try:
            from hardware import valid_evidence
        except ImportError:
            import runpy
            valid_evidence = runpy.run_path(str(
                Path(__file__).resolve().parents[1] / "src/flagos_op/hardware.py"
            ))["valid_evidence"]
    require(diagnostic["attached"] is True and diagnostic["profile"] == stack["name"],
            "Wrong profile or inactive integration")
    for package in ("torch", "flag_gems"):
        versions = diagnostic["versions"][package]
        require(isinstance(versions, list) and stack[package] in versions,
                f"Incompatible {package} version")
    hardware = diagnostic["hardware"]
    require(valid_evidence(hardware), "Invalid accelerator model evidence")
    for field in ("vendor_name", "device_name"):
        require(isinstance(hardware[field], str) and hardware[field].casefold() in
                [x.casefold() for x in stack[field + "s"]], f"Wrong {field}")
    require(hardware["model_error"] is None and isinstance(hardware["model_name"], str)
            and any(x.casefold() in hardware["model_name"].casefold() for x in stack["model_names"]),
            "Unknown or mismatched hardware model")


def check_report(report, manifest, digest, file_count):
    """Return the validated profile. No report can grant a management approval."""
    profile = report["profile"]
    require(report["schema_version"] == 1 and report["kind"] == "installed-wheel-light-consumer"
            and report["scope"] == "light-consumer-not-engine-c2", "Unexpected report format")
    require(report["status"] == "passed" and report["errors"] == [], "Failed self-test")
    wheel = report["wheel"]
    require(wheel["sha256"] == report["wheel_sha256"] == digest, "Wrong wheel SHA256")
    require(wheel["files_verified"] == file_count and not wheel["mismatches"],
            "Installed files differ from wheel")
    stacks = [p for p in manifest["profiles"] if p["name"] == profile]
    require(len(stacks) == 1, "Unknown installation profile")
    probe = report["profile_probe"]
    require(probe["status"] == "passed" and probe["profile"] == profile
            and probe["returncode"] == 0 and not probe["diagnostics"]["operators"],
            "Probe mismatch")
    _identity(probe["diagnostics"], stacks[0])
    entries = {e["schema"]: e["operator"] for e in manifest["entries"] if e["profile"] == profile}
    registration = {e["schema"]: e["registration"] for e in manifest["entries"] if e["profile"] == profile}
    require(entries, "Empty profile")
    cases = report["cases"]
    require(all(c["status"] == "passed" and c["returncode"] == 0
                and c["output_match"] is True for c in cases), "Failed or incomplete case")
    baselines = [c for c in cases if c["mode"] == "baseline"]
    require(len(baselines) == 1 and baselines[0]["hits"] == 0
            and not baselines[0]["diagnostics"]["attached"]
            and not baselines[0]["diagnostics"]["operators"], "Invalid unmodified baseline")
    require(set(baselines[0]["outputs"]) == set(entries), "Unexpected baseline operators")
    baseline = {s: _measurement(baselines[0], s) for s in entries}
    require(all(m.get("primary_hits") == 0 for m in baseline.values()), "Unexpected baseline hits")
    pending = {(s, mode) for s in entries for mode in ("only", "all", "context", "spawn")}
    for case in cases:
        if case["mode"] == "baseline":
            continue
        key = (case["schema"], case["mode"])
        require(key in pending, f"Duplicate or unexpected scenario: {key}")
        pending.remove(key)
        schema, mode = key
        diagnostic = case["diagnostics"]
        _identity(diagnostic, stacks[0])
        require(case["operator"] == entries[schema]
                and diagnostic["hardware"] == probe["diagnostics"]["hardware"],
                f"Wrong hardware or operator: {key}")
        if mode == "only":
            require(set(diagnostic["operators"]) == {schema} and set(case["outputs"]) == {schema},
                    f"Non-isolated only_enable: {schema}")
        record = diagnostic["operators"][schema]
        require(record["state"] == ("context_exited" if mode == "context" else "consumed")
                and type(record["hits"]) is int and type(case["hits"]) is int
                and case["hits"] > 0 and record["failures"] == 0
                and record["schema"] == schema and record["profile"] == profile,
                f"{key}: no valid custom consumption")
        measured, expected = _measurement(case, schema), baseline[schema]
        inference = measured.get("inference_hits", 0)
        require(measured.get("primary_hits") == case["hits"]
                and case.get("inference_hits", 0) == inference and type(inference) is int
                and inference >= 0 and record["hits"] >= case["hits"] + inference,
                f"{key}: inconsistent consumer counters")
        # Other consumers may call the same operator. Serialization also calls
        # detach, but must never be counted toward the primary test.
        if mode == "only" and schema != "detach":
            require(record["hits"] == case["hits"] + inference,
                    f"{key}: unexpected hits outside isolated consumer")
        if registration[schema] == "paired":
            require(_output(expected["inference_output"], schema) and expected["inference_hits"] == 0
                    and _output(measured["inference_output"], schema)
                    and compare_outputs(expected["inference_output"], measured["inference_output"])
                    and inference > 0,
                    f"{key}: missing or incorrect inference result")
        device_key = "CUDA" if stacks[0]["device_names"] == ["cuda"] else "PrivateUse1"
        keys = {
            "device": {device_key},
            "autograd": {"Autograd" + device_key},
            "paired": {"Autograd" + device_key, device_key},
        }[registration[schema]]
        require(keys.issubset(record["registered_keys"]), f"{key}: incomplete key registration")
        require(measured["input_sha256"] == expected["input_sha256"]
                and all(compare_outputs(expected[k], measured[k])
                        for k in ("output", "consumer_output")), f"{key}: mismatched output or input")
    require(not pending, f"Missing scenarios: {sorted(pending)}")
    return profile


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("reports", nargs="*", type=Path)
    args = parser.parse_args(argv)
    manifest, digest, count = read_wheel(args.wheel)
    expected = {p["name"] for p in manifest["profiles"]}
    accepted, errors = set(), []
    for path in args.reports:
        try:
            profile = check_report(json.loads(path.read_text()), manifest, digest, count)
            require(profile not in accepted, f"Duplicate profile: {profile}")
            accepted.add(profile)
        except (KeyError, ValueError, TypeError, OSError, AttributeError, OverflowError) as exc:
            errors.append(f"{path}: {exc}")
    missing = expected - accepted
    with ZipFile(args.wheel) as archive:
        fingerprint = hashlib.sha256(archive.read("flagos_op/manifest.json")).hexdigest()
    print(json.dumps({"wheel_sha256": digest, "manifest_sha256": fingerprint,
                      "validated": sorted(accepted),
                      "missing": sorted(missing), "errors": errors,
                      "all_installation_tests_passed": not (errors or missing)},
                     indent=2, ensure_ascii=False))
    return int(bool(errors or missing))


if __name__ == "__main__":
    raise SystemExit(main())
