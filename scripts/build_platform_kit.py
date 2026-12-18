#!/usr/bin/env python3
"""Build a self-contained platform kit from the committed release tree."""
from collections import Counter
from pathlib import Path
import argparse
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile

from check_platform_source import inventory
from release_manifest import ROOT, candidate_manifest


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checksums(files):
    return "".join(f"{digest(data)}  {name}\n" for name, data in sorted(files.items())).encode()


def pack(folder, files):
    stream = io.BytesIO()
    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as archive:
            for name, data in sorted(files.items()):
                info = tarfile.TarInfo(f"{folder}/{name}")
                info.size = len(data)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(data))
    return stream.getvalue()


def build(destination):
    if git("status", "--porcelain", "--untracked-files=normal").strip():
        raise SystemExit("Commit source changes before building a release archive")
    commit = git("rev-parse", "HEAD").decode().strip()
    version = candidate_manifest()["version"]
    prefix = f"FlagOS-OP-{version}"
    wheel = f"flagos_op-{version}-py3-none-any.whl"
    qualification = f"flagos_op-{version}-qualification.zip"
    source = f"{prefix}-source.tar.gz"
    raw = git("archive", "--format=tar", f"--prefix={prefix}/", commit)
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run(["tar", "-xf", "-", "-C", temp, "--no-same-owner"],
                       input=raw, check=True)
        root = Path(temp) / prefix
        subprocess.run([sys.executable, "scripts/build_candidate.py", "--check"], cwd=root, check=True)
        subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation"], cwd=root, check=True)
        subprocess.run([sys.executable, "scripts/build_candidate.py", "--wheel", "dist/" + wheel],
                       cwd=root, check=True)
        outputs = {name: (root / "dist" / name).read_bytes() for name in (wheel, qualification)}
        counts = Counter(c["profile"] for family in ("ascend", "thead", "kunlunxin")
                         for c in inventory(root, family)["cases"])
        files = {name: (root / "tools/platform_kit" / name).read_bytes()
                 for name in ("README.md", "run.py", "installed_checks.py")}
    outputs[source] = gzip.compress(raw, mtime=0)
    metadata = {"version": version, "source_commit": commit, "source_cases": dict(counts),
                "files": {name: digest(data) for name, data in outputs.items()}}
    files["release-metadata.json"] = (json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode()
    for name in (source, qualification):
        files[name] = outputs[name]
    files["SHA256SUMS"] = checksums(files)
    kit = f"{prefix}-platform-tests"
    outputs[kit + ".tar.gz"] = pack(kit, files)
    outputs["SHA256SUMS"] = checksums(outputs)
    destination.mkdir(exist_ok=True, parents=True)
    for name, data in outputs.items():
        (destination / name).write_bytes(data)
    print(f"Built {kit} from {commit} in {destination}")
    print(outputs["SHA256SUMS"].decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/platform-kit")
    build(parser.parse_args().out.resolve())
