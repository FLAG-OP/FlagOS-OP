#!/usr/bin/env python3
"""Run one independent FlagOS-OP platform acceptance step on Linux."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from importlib import metadata

KIT = Path(__file__).resolve().parent
# Kept as test and legacy-import defaults. configure() replaces them from the
# bundled metadata before any real action runs.
SRC = "FlagOS-OP-0.17.0rc3-source.tar.gz"
ZIP = "flagos_op-0.17.0rc3-qualification.zip"
WHEEL = "flagos_op-0.17.0rc3-py3-none-any.whl"
HASHES = {}
SOURCE_COMMIT = None
PROFILES = {
    "ascend910": ("ascend", 15),
    "ascend910-c2-vllm": ("ascend", 27),
    "thead-ppu": ("thead", 33),
    "thead-ppu-c2": ("thead", 27),
    "p800-kunlunxin": ("kunlunxin", 0),
    "p800-kunlunxin-gems5": ("kunlunxin", 0),
}
TARGETS = ("ascend910", "thead-ppu-c2", "p800-kunlunxin", "p800-kunlunxin-gems5")


def configure():
    global HASHES, SOURCE_COMMIT, SRC, ZIP, WHEEL
    config = json.loads((KIT / "release-metadata.json").read_text(encoding="utf-8"))
    version = config.get("version")
    check(isinstance(version, str) and re.fullmatch(r"0\.17\.0rc\d+", version),
          "Invalid release metadata version")
    SRC = f"FlagOS-OP-{version}-source.tar.gz"
    ZIP = f"flagos_op-{version}-qualification.zip"
    WHEEL = f"flagos_op-{version}-py3-none-any.whl"
    check(re.fullmatch(r"[0-9a-f]{40}", config["source_commit"]), "Invalid source commit")
    hashes = config["files"]
    check(all(n in hashes for n in (SRC, ZIP, WHEEL)),
          "Release metadata filenames do not match its version")
    check(all(re.fullmatch(r"[0-9a-f]{64}", hashes[n]) for n in (SRC, ZIP, WHEEL)),
          "Missing or invalid artifact hashes")
    counts = config["source_cases"]
    check(all(type(counts.get(p)) is int and counts[p] > 0 for p in PROFILES),
          "Missing or invalid source plan counts")
    HASHES, SOURCE_COMMIT = hashes, config["source_commit"]
    PROFILES.update({p: (family, counts[p]) for p, (family, _) in PROFILES.items()})


def check(value, reason):
    if not value:
        raise RuntimeError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(root):
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and "__pycache__" not in p.parts
        and ".pytest_cache" not in p.parts
    }


class Run:
    def __init__(self, args):
        self.args = args
        self.profile = args.profile
        self.family, self.selected = PROFILES[self.profile]
        base = (args.results or (KIT / "runs")).resolve()
        base.mkdir(parents=True, exist_ok=True)
        self.root = Path(
            tempfile.mkdtemp(prefix=f"{args.profile}-{args.action}-", dir=base)
        )
        self.out = self.root / "evidence"
        self.out.mkdir()
        self.src = self.root / "src"
        self.qual = self.root / "qual"
        self.info = {
            "action": args.action,
            "profile": args.profile,
            "status": "failed",
            "source_commit": SOURCE_COMMIT,
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "hashes": {},
            "commands": [],
        }
        print("Run directory:", self.root, flush=True)

    def call(self, label, command, *, cwd=None, expect=(0,)):
        log = self.out / (label + ".log")
        err = self.out / (label + ".err")
        record = {
            "name": label,
            "command": list(map(str, command)),
            "log": log.name,
            "stderr": err.name,
            "cwd": str(cwd or self.src),
            "expected": list(expect),
        }
        self.info["commands"].append(record)
        print(f"[{label}] running", flush=True)
        env = os.environ.copy()
        for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE", "PYTHONUSERBASE"):
            env.pop(key, None)
        env.update(
            PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", FLAGOS_OP_DISABLE="1"
        )
        if label == "installed":
            env.pop("FLAGOS_OP_DISABLE", None)
        with log.open("xb") as out, err.open("xb") as errors:
            result = subprocess.run(
                command, cwd=cwd or self.src, stdout=out, stderr=errors, env=env
            )
        record["returncode"] = result.returncode
        print(
            f"[{label}] exit {result.returncode}, expected {list(expect)}", flush=True
        )
        check(result.returncode in expect, f"{label} failed. See {log} and {err}")
        return log

    def python(self, label, *args, **kwargs):
        return self.call(label, [sys.executable, *args], **kwargs)

    def verify(self, file):
        actual = digest(file)
        self.info["hashes"][file.name] = actual
        check(actual == HASHES[file.name], f"SHA256 mismatch for {file.name}: {actual}")

    def prepare(self):
        self.call("kit-integrity", ["sha256sum", "-c", "SHA256SUMS"], cwd=KIT)
        self.verify(KIT / SRC)
        self.verify(KIT / ZIP)
        self.src.mkdir()
        self.call(
            "extract-source",
            ["tar", "-xzf", KIT / SRC, "--strip-components=1", "--no-same-owner"],
        )
        if self.args.action in ("manage", "installed"):
            self.qual.mkdir()
            self.python(
                "extract-qual",
                "-I",
                "-m",
                "zipfile",
                "-e",
                KIT / ZIP,
                self.qual,
                cwd=self.qual,
            )
            self.call(
                "qualification-integrity",
                ["sha256sum", "-c", "SHA256SUMS"],
                cwd=self.qual,
            )
            self.verify(self.qual / WHEEL)

    def manage(self):
        versions = {}
        for package in ("build", "hatchling", "PyYAML", "packaging", "pytest", "torch"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
        self.info["build_environment"] = versions
        for script in (
            "build_ops_index",
            "build_env_index",
            "build_base_image_index",
            "evidence_check",
            "build_candidate",
        ):
            self.python(
                script,
                "scripts/" + script + ".py",
                *([] if script == "evidence_check" else ["--check"]),
            )
        self.python("build", "-m", "build", "--wheel", "--no-isolation")
        self.python(
            "qualification-build",
            "scripts/build_candidate.py",
            "--wheel",
            "dist/" + WHEEL,
        )
        built = {file: digest(self.src / "dist" / file) for file in (WHEEL, ZIP)}
        self.info["rebuilt_sha256"] = built
        manifest = read(self.qual / "manifest.json")
        entries, exclusions = manifest["entries"], manifest["exclusions"]
        records = [
            (e["operator"], s["profile"]) for e in entries for s in e["source_records"]
        ]
        excluded = [(e["operator"], e["profile"]) for e in exclusions]
        counts = {
            "operators": len({e["operator"] for e in entries}),
            "environments": len(manifest["profiles"]),
            "combinations": len(entries),
            "mapped": len(records),
            "excluded": len(excluded),
            "unique_source_records": len(set(records + excluded)),
        }
        self.info["coverage"] = counts
        write(
            self.out / "mapping.json",
            {"counts": counts, "selected": entries, "excluded": exclusions},
        )
        check(
            list(counts.values()) == [20, 6, 53, 64, 10, 74]
            and all(e["reason"] for e in exclusions),
            "Unexpected source coverage or exclusion reason missing",
        )
        self.python(
            "source-plan",
            "scripts/check_platform_source.py",
            "--family",
            self.family,
            "--output",
            self.out / "source-plan.json",
        )
        self.python(
            "upstream-plan",
            "scripts/check_upstream_support.py",
            "--plan-only",
            "--output",
            self.out / "upstream-plan.json",
        )
        plan = read(self.out / "source-plan.json")
        check(
            Counter(c["profile"] for c in plan["cases"])
            == Counter({p: n for p, (f, n) in PROFILES.items() if f == self.family}),
            "Unexpected source plan counts",
        )
        check(
            len(read(self.out / "upstream-plan.json")["inventory"]["rows"]) == 67,
            "Unexpected upstream inventory",
        )
        check(
            all(built[name] == HASHES[name] for name in built),
            "Rebuild differs. Retain hashes, use the original wheel for device tests.",
        )

    def develop(self):
        op = "rc_probe_" + self.family
        rel = Path("reports") / self.family / self.profile

        def docs(label, name, strict=False, code=0):
            path = self.python(
                label,
                "scripts/check_operator_docs.py",
                "--operator",
                name,
                "--profile",
                self.profile,
                *(["--strict"] if strict else []),
                expect=(code,),
            )
            data = read(path)
            check(not data["errors"], "Documentation structure errors")
            return data

        expected = ([] if self.family == "ascend" or self.profile == "p800-kunlunxin"
                    else ["shape"] if self.profile == "p800-kunlunxin-gems5"
                    else ["dtype", "shape", "backward", "kernel", "op", "golden"])
        for label, strict in (("embedding", False), ("embedding-strict", True)):
            report = docs(label, "embedding", strict, int(strict and bool(expected)))
            check(
                report["missing_items"] == expected and not report["draft"],
                "Embedding summary changed",
            )
        create = [
            "scripts/new_operator.py",
            "--operator",
            op,
            "--profile",
            self.profile,
        ]
        self.python("create", *create)
        folder = self.src / "ops" / op / rel
        self.info["draft"] = str(folder)
        check(docs("draft", op)["status"] == "draft", "Expected draft")
        check(
            docs("draft-strict", op, True, 1)["draft"],
            "Strict draft diagnostics missing",
        )
        # Exercise one real local observation without claiming accelerator evidence.
        observation = {
            "python": sys.version.split()[0],
            "purpose": "template rehearsal only",
            "hardware_validated": False,
        }
        write(folder / "evidence/toolchain.json", observation)
        note = f"\n模板演练所用 Python 为 {observation['python']}，仅记录工具版本。[本次采集](evidence/toolchain.json)\n"
        with (folder / "README.md").open("a", encoding="utf-8") as stream:
            stream.write(note)
        draft_before = snapshot(self.src / "ops" / op)
        self.python("duplicate", *create, expect=(2,))
        check(
            "already exists" in (self.out / "duplicate.err").read_text()
            and snapshot(self.src / "ops" / op) == draft_before,
            "Duplicate draft not safely rejected",
        )
        extension = next((name for name in ("clone", "linear", "gelu", "softmax")
                          if not (self.src / "ops" / name / rel).exists()), None)
        check(extension is not None, "No unused profile workspace for extension rehearsal")
        clone = self.src / "ops" / extension
        before = snapshot(clone)
        self.python(
            "extend",
            "scripts/new_operator.py",
            "--operator",
            extension,
            "--profile",
            self.profile,
        )
        after = snapshot(clone)
        check(
            all(after.get(k) == v for k, v in before.items())
            and after.keys() > before.keys()
            and all(Path(k).is_relative_to(rel) for k in after.keys() - before.keys()),
            "Existing clone content changed",
        )
        check(docs("clone-draft", extension)["draft"], "Expected extension draft")
        self.python("index-check", "scripts/build_ops_index.py", "--check")
        self.python("index-first", "scripts/build_ops_index.py")
        first = snapshot(self.src / "ops")
        self.python("index-second", "scripts/build_ops_index.py")
        check(
            first == snapshot(self.src / "ops")
            and snapshot(self.src / "ops" / op) == draft_before,
            "Generated index is not stable or the handwritten draft was changed",
        )
        check(
            op not in (self.src / "ops/README.md").read_text(),
            "Draft appeared in the delivery table",
        )
        docs("draft-final", op)
        self.python(
            "template-tests",
            "-m",
            "pytest",
            "-q",
            "tests/unit/test_operator_template.py",
            "tests/unit/test_new_operator.py",
            "tests/unit/test_check_operator_docs.py",
        )

    def environment(self):
        path = self.python(
            "check-env", "scripts/check_env.py", "--device", self.profile, expect=(0, 1)
        )
        if self.info["commands"][-1]["returncode"] == 1:
            self.info["environment_review"] = (
                "Review differences in " + path.name + " and check-env.err"
            )
            print(
                "Environment differences require separate review. See", path, flush=True
            )

    def source(self):
        self.environment()
        path = self.out / (self.profile + "-source.json")
        self.python(
            "source",
            "scripts/check_platform_source.py",
            "--family",
            self.family,
            "--profile",
            self.profile,
            "--device",
            "0",
            "--run",
            "--output",
            path,
            expect=(0, 1),
        )
        report = read(path)
        cases = [c for c in report["cases"] if c["profile"] == self.profile]
        counts = Counter(c["status"] for c in cases)
        self.info["source_status"] = counts
        if counts["blocked"] == len(cases) and cases:
            self.info["status"] = "blocked"
        check(
            len(cases) == self.selected
            and report["status"] == "passed"
            and not report["errors"],
            f"Source results need review: {dict(counts)}. See {path}",
        )

    def upstream(self):
        self.environment()
        path = self.out / (self.profile + "-upstream.json")
        device = "npu:0" if self.family == "ascend" else "cuda:0"
        self.python(
            "probes",
            "scripts/check_upstream_support.py",
            "--platform",
            self.family,
            "--device",
            device,
            "--output",
            path,
        )
        report = read(path)
        self.info["failed_probes"] = report["failed_probes"]
        check(
            len(report["cases"]) == 10
            and report["status"] in ("completed", "completed-with-failures"),
            f"Upstream probe report is incomplete: {path}",
        )
        if report["failed_probes"]:
            self.info["upstream_review"] = (
                "Probe failures are recorded and do not block the custom-wheel "
                f"acceptance. Inspect {path} and its failed_probes field."
            )

    def installed(self):
        self.environment()
        self.python(
            "installed",
            "-I",
            KIT / "installed_checks.py",
            "--disposable",
            "--profile",
            self.profile,
            "--qual",
            self.qual,
            "--out",
            self.out,
            cwd=self.qual,
            expect=(0, 1),
        )
        result = read(self.out / "installed-summary.json")
        if result["cleanup"] == "not-installed":
            self.info["status"] = "blocked"
        check(
            self.info["commands"][-1]["returncode"] == 0
            and result["status"] == "passed"
            and result["cleanup"] == "restored",
            "Review installed-summary.json and installed-checks/. Confirm cleanup before retrying.",
        )

    def run(self):
        try:
            self.prepare()
            getattr(self, self.args.action)()
            self.info["status"] = "passed"
        except Exception:
            self.info["error"] = traceback.format_exc()
            print(self.info["error"], file=sys.stderr)
        finally:
            write(self.out / "summary.json", self.info)
            print("Result:", self.info["status"], "Evidence:", self.out, flush=True)
        return int(self.info["status"] != "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("manage", "develop", "source", "upstream", "installed")
    )
    parser.add_argument("profile", choices=tuple(PROFILES))
    parser.add_argument(
        "--disposable",
        action="store_true",
        help="Confirm a clean, disposable installed-test interpreter",
    )
    parser.add_argument(
        "--results",
        type=Path,
        help="Writable parent for independent run directories (default: runs)",
    )
    args = parser.parse_args()
    if sys.version_info < (3, 10) or sys.flags.optimize:
        parser.error("Use Python 3.10 or newer without -O")
    if args.action != "source" and args.profile not in TARGETS:
        parser.error("Use the installation profile for this action")
    if (args.action == "installed") != args.disposable:
        parser.error("--disposable is required exclusively for installed")
    try:
        configure()
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        parser.error(f"Release metadata invalid: {exc}")
    return Run(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
