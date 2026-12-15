"""Create a wheel allowlist from the tracked candidate and profile records."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def candidate_manifest(root=ROOT):
    """Return the exact installation matrix and source files used for the wheel."""
    spec = _read(root / "configs/release/candidates.yaml")
    if spec["schema"] != 1 or not spec.get("profiles"):
        raise ValueError("Invalid candidate specification")
    manifest = {"schema": 1, "stage": "qualification", "version": spec["version"],
                "profiles": [], "entries": [], "sources": {},
                "bootstrap_sha256": sha256(root / "packaging/flagos_op.pth"),
                "runtime": {name: sha256(root / "src/flagos_op" / name) for name in
                            ("__init__.py", "adapters.py", "bootstrap.py", "runtime.py")}}
    for profile, fields in spec["profiles"].items():
        if not re.fullmatch(r"[a-z0-9-]+", profile) or not fields["operators"]:
            raise ValueError(f"Invalid profile {profile}")
        lock = _read(root / "configs/env" / f"{profile}.lock.yaml")
        family = lock["family"]
        if fields["vendor_names"] != [family] or lock["name"] != profile:
            raise ValueError(f"Vendor/profile mismatch for {profile}")
        resolved = {key: fields[key] for key in ("vendor_names", "device_names", "model_names")}
        resolved.update(name=profile, torch=lock["packages"]["torch"],
                        flag_gems=lock["packages"]["flag_gems"])
        if not all(resolved.values()) or not all(
            isinstance(resolved[key], list) and all(isinstance(value, str) and value.strip()
            for value in resolved[key]) for key in ("vendor_names", "device_names", "model_names")
        ):
            raise ValueError(f"Incomplete hardware identity for {profile}")
        manifest["profiles"].append(resolved)
        schemas = set()
        policies = fields.get("registration", {})
        if not set(policies).issubset(fields["operators"]):
            raise ValueError(f"Registration references an unknown operator in {profile}")
        for operator, backend in fields["operators"].items():
            policy = policies.get(operator, "device")
            if policy not in ("device", "autograd", "paired"):
                raise ValueError(f"Invalid registration for {operator}/{profile}")
            if not all(re.fullmatch(r"[a-z_][a-z_0-9]*", s) for s in (operator, backend)):
                raise ValueError("Invalid operator or backend module")
            meta = spec["operators"][operator]
            if meta["schema"] in schemas:
                raise ValueError(f"Duplicate ATen schema in {profile}")
            schemas.add(meta["schema"])
            op_dir = root / "ops" / operator
            report = op_dir / "reports" / family / profile / "manifest.yaml"
            record = _read(report)
            evidence = record["evidence"]
            op_record = _read(op_dir / "manifest.yaml")
            if (op_record.get("delivery_status") == "in-development"
                    or record.get("delivery_status") == "in-development"
                    or profile not in op_record["platforms"][family]["profiles"]):
                raise ValueError(f"Unregistered or draft candidate: {report}")
            if (record["operator"], record["family"], record["profile"],
                    evidence["profile"]) != (operator, family, profile, profile):
                raise ValueError(f"Report identity mismatch: {report}")
            if (evidence["level"] not in ("C1", "C2") or not evidence.get("basis")
                    or evidence.get("status") not in (None, "PASS")):
                raise ValueError(f"Not a consumer-tested candidate: {operator}/{profile}")
            if evidence.get("report") and not (root / evidence["report"]).is_file():
                raise ValueError(f"Missing evidence file: {report}")
            entry = {key: value for key, value in meta.items() if key != "dependencies"}
            entry.update(operator=operator, profile=profile, backend=backend,
                         registration=policy,
                         adapter="flagos_op.adapters:make", function_name=meta["schema"],
                         evidence_level=evidence["level"], review=evidence.get("status"),
                         source=report.relative_to(root).as_posix())
            manifest["entries"].append(entry)
            files = [f"kernel/{backend}.py", *meta.get("dependencies", [])]
            for name in files:
                if not re.fullmatch(r"reference\.py|kernel/[a-z_][a-z_0-9]*\.py", name):
                    raise ValueError(f"Not an operator runtime file: {name}")
                path = op_dir / name
                if not path.resolve().is_relative_to(op_dir.resolve()) or not path.is_file():
                    raise ValueError(f"Missing or external source: {path}")
                manifest["sources"][path.relative_to(root).as_posix()] = sha256(path)
    return manifest


def manifest_json(manifest):
    return json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def approved_entries(root=ROOT):
    """Release approval is separate from the existence of a candidate adapter."""
    if __package__:
        from .check_qualification import check_report
    else:
        from check_qualification import check_report
    decisions = json.loads((root / "configs/release/approved.json").read_text())
    entries = decisions["entries"]
    if not isinstance(entries, list):
        raise ValueError("Invalid approval entries")
    if not entries:
        return set()
    digest = decisions.get("wheel_sha256", "")
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Missing candidate wheel SHA256 for approval")
    manifest = candidate_manifest(root)
    binding = hashlib.sha256(manifest_json(manifest).encode()).hexdigest()
    if (decisions["version"] != manifest["version"]
            or decisions.get("manifest_sha256") != binding):
        raise ValueError("Release approval belongs to a different candidate")
    candidates = {(e["operator"], e["profile"]) for e in manifest["entries"]}
    accepted = set()
    verified = {}
    for e in entries:
        key = e["operator"], e["profile"]
        if (key in accepted or key not in candidates or not e.get("reviewer", "").strip()
                or not e.get("report")):
            raise ValueError(f"Invalid, duplicate or unreviewed approval: {key}")
        report = (root / e["report"]).resolve()
        if not report.is_relative_to(root.resolve()) or not report.is_file():
            raise ValueError(f"Invalid approval report: {report}")
        if report not in verified:
            count = len(manifest["runtime"]) + len(manifest["sources"]) + 2
            verified[report] = check_report(json.loads(report.read_text()), manifest, digest, count)
        if verified[report] != e["profile"]:
            raise ValueError(f"Approval profile does not match self-test: {key}")
        accepted.add(key)
    return accepted
