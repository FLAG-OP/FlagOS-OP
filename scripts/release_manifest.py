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


def _sources(root):
    if __package__:
        from .operator_reports import aggregate
    else:
        from operator_reports import aggregate
    records = {}
    for op in aggregate(root)["operators"]:
        for family, platform in op["platforms"].items():
            for rec in platform["evidence"]:
                key = (rec["profile"], op["name"])
                if key in records:
                    raise ValueError(f"Duplicate source evidence: {key}")
                records[key] = (family, rec)
    return records


def _path(root, relative):
    path = root / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or external source: {path}")
    return path


def _direct_probe(root, fields, family, operator):
    path = fields.get("direct_evidence")
    if not path:
        raise ValueError(f"Routing boundary needs direct evidence: {operator}")
    probe = json.loads(_path(root, path).read_text())["items"]
    if family == "ascend":
        result = probe.get("a1", {})
        valid = result.get("rc") == 0 and result.get("result", {}).get(operator)
    elif family == "thead":
        result = probe.get(operator, {}).get("items", {}).get(operator, {})
        valid = result.get("available") is True
    else:
        valid = False
    if not valid:
        raise ValueError(f"Missing direct probe for {operator} in {path}")
    return path


def _release_sources(root, spec):
    records = _sources(root)
    assigned, excluded = {}, []
    for group in spec.get("exclusions", []):
        for profile in group["profiles"]:
            for operator, reason in group["reasons"].items():
                key = (profile, operator)
                if key not in records or key in assigned or not isinstance(reason, str) or not reason.strip():
                    raise ValueError(f"Invalid source exclusion: {key}")
                assigned[key] = None
                family, rec = records[key]
                excluded.append(dict(profile=profile, family=family, operator=operator,
                                     evidence_level=rec["level"], reason=reason))
    sources = {}
    for target, fields in spec["profiles"].items():
        family, = fields["vendor_names"]
        names = set(fields["operators"])
        for profile, scope in fields.get("evidence", {}).items():
            if (profile == target or not scope.get("reason", "").strip() or not scope["operators"]
                    or not set(scope["operators"]) <= names):
                raise ValueError(f"Invalid source mapping: {profile} to {target}")
        direct = [(target, n, None) for n in fields["operators"] if (target, n) in records]
        mapped = [(p, n, scope["reason"]) for p, scope in fields.get("evidence", {}).items()
                  for n in scope["operators"]]
        for p, n, reason in direct + mapped:
            key = (p, n)
            if key not in records or records[key][0] != family or key in assigned:
                raise ValueError(f"Invalid or duplicate source mapping: {key} to {target}")
            rec = records[key][1]
            if (rec["level"] not in ("C1", "C2", "C2-routing-boundary") or not rec.get("basis")
                    or rec.get("status") not in (None, "PASS")):
                raise ValueError(f"Not a reviewed consumer candidate: {key}")
            if rec.get("report"):
                _path(root, rec["report"])
            source = f"ops/{n}/reports/{family}/{p}/manifest.yaml"
            ref = dict(profile=p, level=rec["level"], review=rec.get("status"), path=source)
            if reason:
                ref["reason"] = reason
            if rec["level"] == "C2-routing-boundary":
                if rec.get("status") != "PASS":
                    raise ValueError(f"Unreviewed routing boundary: {key}")
                ref["direct_evidence"] = _direct_probe(root, fields, family, n)
            assigned[key] = target
            sources.setdefault((target, n), []).append(ref)
    missing = set(records) - set(assigned)
    if missing:
        raise ValueError(f"Unaccounted source profiles: {sorted(missing)}")
    return sources, excluded


def candidate_manifest(root=ROOT):
    """Return the exact installation matrix and source files used for the wheel."""
    spec = _read(root / "configs/release/candidates.yaml")
    if spec["schema"] != 1 or not spec.get("profiles"):
        raise ValueError("Invalid candidate specification")
    sources, excluded = _release_sources(root, spec)
    manifest = {"schema": 1, "stage": "qualification", "version": spec["version"],
                "exclusions": excluded,
                "profiles": [], "entries": [], "sources": {},
                "bootstrap_sha256": sha256(root / "packaging/flagos_op.pth"),
                "runtime": {name: sha256(root / "src/flagos_op" / name) for name in
                            ("__init__.py", "adapters.py", "foundation.py", "bootstrap.py",
                             "runtime.py", "p800_autograd.py", "p800_csr_autograd.py",
                             "p800_linear_route.py",
                             "hardware.py")}}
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
        if any(all(p[k] == resolved[k] for k in resolved if k != "name")
               for p in manifest["profiles"]):
            raise ValueError(f"Ambiguous runtime profile: {profile}")
        manifest["profiles"].append(resolved)
        for relative in fields.get("shared", []):
            if not re.fullmatch(r"common/[a-z_][a-z_0-9]*\.py", relative):
                raise ValueError(f"Invalid shared module: {relative}")
            manifest["sources"][relative] = sha256(_path(root, relative))
        schemas = set()
        policies = fields.get("registration", {})
        if not (set(policies) | set(fields.get("overrides", {}))).issubset(fields["operators"]):
            raise ValueError(f"Registration references an unknown operator in {profile}")
        for operator, backend in fields["operators"].items():
            policy = policies.get(operator, "device")
            if policy not in ("device", "autograd", "paired"):
                raise ValueError(f"Invalid registration for {operator}/{profile}")
            if not all(re.fullmatch(r"[a-z_][a-z_0-9]*", s) for s in (operator, backend)):
                raise ValueError("Invalid operator or backend module")
            override = fields.get("overrides", {}).get(operator, {})
            if not set(override) <= {"schema", "scope"}:
                raise ValueError(f"Invalid override for {operator}/{profile}")
            meta = {**spec["operators"][operator], **override}
            if meta["schema"] in schemas:
                raise ValueError(f"Duplicate ATen schema in {profile}")
            schemas.add(meta["schema"])
            op_dir = root / "ops" / operator
            refs = sources.get((profile, operator))
            if not refs:
                raise ValueError(f"Missing source evidence: {profile}/{operator}")
            evidence = refs[0]
            entry = {key: value for key, value in meta.items() if key != "dependencies"}
            adapter = meta.get("adapter", "flagos_op.adapters:make")
            if adapter not in ("flagos_op.adapters:make", "flagos_op.foundation:make"):
                raise ValueError(f"Unknown adapter: {adapter}")
            entry.update(operator=operator, profile=profile, backend=backend,
                         registration=policy,
                         adapter=adapter, function_name=meta["schema"],
                         evidence_level=evidence["level"], review=evidence["review"],
                         source=evidence["path"], source_records=refs)
            manifest["entries"].append(entry)
            files = [f"kernel/{backend}.py", *meta.get("dependencies", [])]
            for name in files:
                if not re.fullmatch(r"reference\.py|kernel/(?:backends/)?[a-z_][a-z_0-9]*\.py", name):
                    raise ValueError(f"Not an operator runtime file: {name}")
                path = _path(op_dir, name)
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
