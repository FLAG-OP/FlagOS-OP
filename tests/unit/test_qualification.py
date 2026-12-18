"""CPU-only validation of report rejection, using explicitly simulated measurements.

Passing fixtures exercise the format validator, and are not hardware evidence or
management approvals. All report/decision files are isolated in pytest tmp_path.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pytest

from scripts import build_candidate, check_qualification as qualification
from scripts import release_manifest as release


ROOT = Path(__file__).resolve().parents[2]
DIGEST = "a" * 64


@pytest.fixture(scope="module")
def manifest_source():
    return release.candidate_manifest(ROOT)


@pytest.fixture
def manifest(manifest_source):
    return deepcopy(manifest_source)


def diagnostic(stack, operators=None, attached=True):
    return {
        "attached": attached, "profile": stack["name"], "operators": operators or {},
        "versions": {"torch": [stack["torch"]], "flag_gems": [stack["flag_gems"]]},
        "hardware": {"vendor_name": stack["vendor_names"][0], "device_name": stack["device_names"][0],
                     "model_name": stack["model_names"][0], "model_error": None},
    }


def measured(schema=None):
    value = {"shape": [2], "dtype": "torch.float32", "values": [0.25, 0.5]}
    if schema == "_efficient_attention_forward":
        meta = {"shape": [], "dtype": "torch.int64", "values": [], "scope": "dropout-zero-metadata"}
        value = [value, deepcopy(value), meta, deepcopy(meta), 4, 4]
    elif schema == "detach":
        value = [value, True, False]
    elif schema in ("empty_like", "empty_strided"):
        value = [value, [1, 8] if schema == "empty_like" else [7, 1]]
    return {"input_sha256": "b" * 64,
            "output": value, "primary_hits": 0,
            "consumer_output": {"shape": [1], "dtype": "torch.float32", "values": [0.75]},
            "samples_ms": [1.0, 2.0, 3.0, 4.0, 5.0], "iterations": 5, "median_ms": 3.0}


def simulated_report(manifest, stack):
    profile = stack["name"]
    entries = [e for e in manifest["entries"] if e["profile"] == profile]
    baseline = {"mode": "baseline", "status": "passed", "returncode": 0,
                "output_match": True, "hits": 0, "diagnostics": diagnostic(stack, attached=False),
                "outputs": {e["schema"]: measured(e["schema"]) for e in entries}}
    cases = [baseline]
    for entry in entries:
        schema = entry["schema"]
        key = "CUDA" if stack["device_names"] == ["cuda"] else "PrivateUse1"
        if entry["registration"] == "paired":
            baseline["outputs"][schema].update(inference_output=measured(schema)["output"], inference_hits=0)
        for mode in ("only", "all", "context", "spawn"):
            keys = {"paired": ["Autograd" + key, key], "device": [key], "autograd": ["Autograd" + key]}
            record = {"schema": schema, "profile": profile, "hits": 5, "failures": 0,
                      "registered_keys": keys[entry["registration"]],
                      "state": "context_exited" if mode == "context" else "consumed"}
            output = measured(schema)
            output["primary_hits"] = 5
            if entry["registration"] == "paired":
                record["hits"] += 1
                output.update(inference_output=measured(schema)["output"], inference_hits=1)
            cases.append({"schema": schema, "operator": entry["operator"], "mode": mode,
                          "inference_hits": output.get("inference_hits", 0),
                          "status": "passed", "returncode": 0, "output_match": True, "hits": 5,
                          "diagnostics": diagnostic(stack, {schema: record}), "outputs": {schema: output}})
    return {"schema_version": 1, "kind": "installed-wheel-light-consumer",
            "scope": "light-consumer-not-engine-c2", "status": "passed", "errors": [],
            "profile": profile, "wheel_sha256": DIGEST,
            "wheel": {"sha256": DIGEST, "files_verified": file_count(manifest), "mismatches": []},
            "profile_probe": {"profile": profile, "status": "passed", "returncode": 0,
                              "diagnostics": diagnostic(stack)}, "cases": cases}


def file_count(manifest):
    return len(manifest["runtime"]) + len(manifest["sources"]) + 2


@pytest.fixture
def report(manifest):
    return simulated_report(manifest, manifest["profiles"][0])


def validate(report, manifest):
    return qualification.check_report(report, manifest, DIGEST, file_count(manifest))


def test_simulated_reports_validate_all_real_candidate_profiles(manifest):
    for stack in manifest["profiles"]:
        assert validate(simulated_report(manifest, stack), manifest) == stack["name"]


def test_device_only_case_requires_recorded_key(report, manifest):
    case = next(case for case in report["cases"] if case.get("operator") == "gelu")
    case["diagnostics"]["operators"][case["schema"]]["registered_keys"] = []
    with pytest.raises(ValueError, match="incomplete key registration"):
        validate(report, manifest)


@pytest.mark.parametrize("mutation", ("inference-hits", "inference-output", "keys"))
def test_paired_registration_requires_both_grad_and_inference(report, manifest, mutation):
    case = next(case for case in report["cases"] if case["mode"] == "only"
                and "inference_output" in case["outputs"][case["schema"]])
    output = case["outputs"][case["schema"]]
    if mutation == "inference-hits":
        output["inference_hits"] = 0
    elif mutation == "inference-output":
        output["inference_output"]["values"][0] += 100
    else:
        case["diagnostics"]["operators"][case["schema"]]["registered_keys"].pop()
    with pytest.raises(ValueError):
        validate(report, manifest)


@pytest.mark.parametrize("mutation", (
    "output", "consumer", "input", "shape", "nonfinite", "model", "model-error", "vendor", "device",
    "torch", "gems", "duplicate", "missing", "empty", "sha", "files", "baseline-hits",
    "hits", "counter", "failure", "state", "profile", "scope", "median", "zero-time",
    "nan-time", "iterations", "missing-samples", "only-leak", "false-match", "wrong-operator",
))
def test_tampered_or_incomplete_reports_rejected(report, manifest, mutation):
    case = report["cases"][1]
    schema = case["schema"]
    output = case["outputs"][schema]
    record = case["diagnostics"]["operators"][schema]
    if mutation == "output": output["output"]["values"][0] = 10.0
    elif mutation == "consumer": output["consumer_output"]["values"][0] = 10.0
    elif mutation == "input": output["input_sha256"] = "c" * 64
    elif mutation == "shape": output["output"]["shape"] = [99]
    elif mutation == "nonfinite": output["output"]["values"][0] = float("nan")
    elif mutation == "model": case["diagnostics"]["hardware"]["model_name"] = "unsupported-model"
    elif mutation == "model-error": case["diagnostics"]["hardware"]["model_error"] = "query failed"
    elif mutation == "vendor": case["diagnostics"]["hardware"]["vendor_name"] = "other-vendor"
    elif mutation == "device": case["diagnostics"]["hardware"]["device_name"] = "cpu"
    elif mutation == "torch": case["diagnostics"]["versions"]["torch"] = ["wrong-version"]
    elif mutation == "gems": case["diagnostics"]["versions"]["flag_gems"] = ["wrong-version"]
    elif mutation == "duplicate": report["cases"].append(deepcopy(case))
    elif mutation == "missing": report["cases"].pop()
    elif mutation == "empty": report["cases"] = []
    elif mutation == "sha": report["wheel_sha256"] = "d" * 64
    elif mutation == "files": report["wheel"]["mismatches"] = ["modified.py"]
    elif mutation == "baseline-hits": report["cases"][0]["hits"] = 1
    elif mutation == "hits": case["hits"] = record["hits"] = 0
    elif mutation == "counter": record["hits"] = 999
    elif mutation == "failure": record["failures"] = 1
    elif mutation == "state": record["state"] = "registered"
    elif mutation == "profile": case["diagnostics"]["profile"] = "other-profile"
    elif mutation == "scope": report["scope"] = "engine-c2"
    elif mutation == "median": output["median_ms"] = 999
    elif mutation == "zero-time": output["samples_ms"][0] = 0
    elif mutation == "nan-time": output["samples_ms"][0] = float("nan")
    elif mutation == "iterations": output["iterations"] = 4
    elif mutation == "missing-samples": output["samples_ms"] = []
    elif mutation == "only-leak": case["diagnostics"]["operators"]["unexpected"] = record
    elif mutation == "false-match": case["output_match"] = False
    elif mutation == "wrong-operator": case["operator"] = "other"
    with pytest.raises(ValueError):
        validate(report, manifest)


def make_wheel(tmp_path, manifest):
    wheel = tmp_path / "fixture.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("flagos_op/manifest.json", release.manifest_json(manifest))
        archive.writestr("flagos_op.pth", (ROOT / "packaging/flagos_op.pth").read_bytes())
        for name in manifest["runtime"]:
            archive.writestr("flagos_op/" + name, (ROOT / "src/flagos_op" / name).read_bytes())
        for name in manifest["sources"]:
            archive.writestr("flagos_op/" + name, (ROOT / name).read_bytes())
    return wheel


def test_read_wheel_hashes_actual_sources_without_dist(tmp_path, manifest):
    wheel = make_wheel(tmp_path, manifest)
    loaded, digest, count = qualification.read_wheel(wheel)
    assert loaded == manifest
    assert digest == hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert count == file_count(manifest)


def test_offline_bundle_is_complete_linked_and_reproducible(tmp_path, manifest):
    name = f"flagos_op-{manifest['version']}-py3-none-any.whl"
    wheel = make_wheel(tmp_path, manifest).rename(tmp_path / name)
    first = build_candidate.bundle(wheel, tmp_path / "first")
    second = build_candidate.bundle(wheel, tmp_path / "second")
    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as archive:
        assert set(archive.namelist()) == {
            name, "manifest.json", "LICENSE", "verify_installed.py", "check_qualification.py",
            "README.md", "MATRIX.md", "hardware.py", "SHA256SUMS",
        }
        assert archive.read(name) == wheel.read_bytes()
        assert archive.read("manifest.json").decode() == release.manifest_json(manifest)
        checksums = archive.read("SHA256SUMS").decode().splitlines()
        assert checksums == [f"{hashlib.sha256(archive.read(key)).hexdigest()}  {key}"
                             for key in sorted(archive.namelist()) if key != "SHA256SUMS"]
        readme = archive.read("README.md").decode()
        assert name in readme
        matrix = archive.read("MATRIX.md").decode()
    anchors = re.findall(r'<a id="([^"]+)">', matrix)
    assert anchors and len(anchors) == len(set(anchors))
    for entry in manifest["entries"]:
        target = f"profile-{entry['operator']}-{entry['source_records'][0]['profile']}"
        assert target in anchors
        assert f"[{entry['operator']}](MATRIX.md#{target})" in readme
    for target in re.findall(r"\]\(([^)]+)\)", matrix):
        assert target.startswith("https://") or (target.startswith("#") and target[1:] in anchors)


def test_offline_bundle_rejects_renamed_or_stale_candidate(tmp_path, manifest):
    wheel = make_wheel(tmp_path, manifest)
    with pytest.raises(ValueError, match="current candidate"):
        build_candidate.bundle(wheel, tmp_path / "out")
    manifest["entries"][0]["scope"] = "stale"
    wheel = make_wheel(tmp_path, manifest).rename(
        tmp_path / f"flagos_op-{manifest['version']}-py3-none-any.whl")
    with pytest.raises(ValueError, match="current candidate"):
        build_candidate.bundle(wheel, tmp_path / "out")


@pytest.mark.parametrize("mutation", ("runtime", "startup", "missing", "unexpected"))
def test_wheel_content_tampering_rejected(tmp_path, manifest, mutation):
    wheel = make_wheel(tmp_path, manifest)
    with ZipFile(wheel) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    runtime = "flagos_op/" + next(iter(manifest["runtime"]))
    if mutation == "runtime": members[runtime] += b"\n# tampered\n"
    elif mutation == "startup": members["flagos_op.pth"] += b"\n# tampered\n"
    elif mutation == "missing": del members[runtime]
    elif mutation == "unexpected": members["flagos_op/untracked.py"] = b"pass\n"
    with ZipFile(wheel, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(ValueError):
        qualification.read_wheel(wheel)


@pytest.mark.parametrize("scenario", ("duplicate-profile", "empty-reports", "complete"))
def test_cli_collects_duplicate_and_missing_profiles(tmp_path, manifest, capsys, scenario):
    wheel = make_wheel(tmp_path, manifest)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    reports = []
    for index, stack in enumerate(manifest["profiles"]):
        data = simulated_report(manifest, stack)
        data["wheel_sha256"] = data["wheel"]["sha256"] = digest
        path = tmp_path / f"report-{index}.json"
        path.write_text(json.dumps(data))
        reports.append(str(path))
    if scenario == "duplicate-profile": reports.append(reports[0])
    elif scenario == "empty-reports": reports = []
    exit_code = qualification.main(["--wheel", str(wheel), *reports])
    result = json.loads(capsys.readouterr().out)
    assert (exit_code == 0) == (scenario == "complete")
    if scenario == "duplicate-profile": assert "Duplicate profile" in result["errors"][0]
    if scenario == "empty-reports": assert set(result["missing"]) == {p["name"] for p in manifest["profiles"]}


@pytest.fixture
def approval(tmp_path, monkeypatch, manifest, report):
    monkeypatch.setattr(release, "candidate_manifest", lambda root: manifest)
    folder = tmp_path / "configs/release"
    folder.mkdir(parents=True)
    path = tmp_path / "simulated-report.json"
    path.write_text(json.dumps(report))
    entry = next(e for e in manifest["entries"] if e["profile"] == report["profile"])
    decision = {"version": manifest["version"], "wheel_sha256": DIGEST,
                "manifest_sha256": hashlib.sha256(release.manifest_json(manifest).encode()).hexdigest(),
                "entries": [{"operator": entry["operator"], "profile": entry["profile"],
                             "reviewer": "unit-test-simulation", "report": path.name}]}
    return tmp_path, folder / "approved.json", decision, path, report


def test_valid_simulated_approval_requires_report(approval):
    root, path, decision, _, _ = approval
    path.write_text(json.dumps(decision))
    assert release.approved_entries(root) == {(e["operator"], e["profile"]) for e in decision["entries"]}


@pytest.mark.parametrize("mutation", ("no-report", "missing-file", "zero-hits", "empty-report", "duplicate", "version", "manifest", "sha", "reviewer", "noncandidate", "outside-root"))
def test_unqualified_or_fabricated_decisions_rejected(approval, mutation):
    root, path, decision, report_path, data = approval
    entry = decision["entries"][0]
    if mutation == "no-report": entry["report"] = ""
    elif mutation == "missing-file": report_path.unlink()
    elif mutation == "zero-hits":
        case = data["cases"][1]
        case["hits"] = case["diagnostics"]["operators"][case["schema"]]["hits"] = 0
        report_path.write_text(json.dumps(data))
    elif mutation == "empty-report": report_path.write_text("{}")
    elif mutation == "duplicate": decision["entries"].append(deepcopy(entry))
    elif mutation == "version": decision["version"] = "0.0.0"
    elif mutation == "manifest": decision["manifest_sha256"] = "f" * 64
    elif mutation == "sha": decision["wheel_sha256"] = "e" * 64
    elif mutation == "reviewer": entry["reviewer"] = " "
    elif mutation == "noncandidate": entry["operator"] = "not-a-candidate"
    elif mutation == "outside-root": entry["report"] = "../outside.json"
    path.write_text(json.dumps(decision))
    with pytest.raises((ValueError, KeyError)):
        release.approved_entries(root)


def test_empty_approval_does_not_promote_candidates(tmp_path):
    folder = tmp_path / "configs/release"
    folder.mkdir(parents=True)
    (folder / "approved.json").write_text('{"entries": []}')
    assert release.approved_entries(tmp_path) == set()
