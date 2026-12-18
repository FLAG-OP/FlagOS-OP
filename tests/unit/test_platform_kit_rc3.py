"""Release kit metadata and pre-install failure checks without accelerator access."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location("rc3_kit_" + name,
        ROOT / "tools" / "platform_kit" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def release_config(run):
    return dict(version="0.17.0rc3", source_commit="a" * 40,
                files={name: "b" * 64 for name in (run.SRC, run.ZIP, run.WHEEL)},
                source_cases={p: 17 for p in run.PROFILES})


def test_wrong_profile_checks_the_other_p800_stack():
    wrong = load_script("installed_checks").WRONG_PROFILE
    assert wrong["p800-kunlunxin"] == "p800-kunlunxin-gems5"
    assert wrong["p800-kunlunxin-gems5"] == "p800-kunlunxin"


def test_kit_metadata_drives_hashes_commit_and_source_counts(tmp_path, monkeypatch):
    run = load_script("run")
    config = release_config(run)
    (tmp_path / "release-metadata.json").write_text(json.dumps(config))
    monkeypatch.setattr(run, "KIT", tmp_path)
    run.configure()
    assert run.SOURCE_COMMIT == config["source_commit"]
    assert run.HASHES == config["files"]
    assert run.PROFILES["p800-kunlunxin"] == ("kunlunxin", 17)
    assert run.PROFILES["p800-kunlunxin-gems5"] == ("kunlunxin", 17)
    assert {"p800-kunlunxin", "p800-kunlunxin-gems5"}.issubset(run.TARGETS)


@pytest.mark.parametrize("fault", ["version", "hash", "source-count", "commit"])
def test_kit_rejects_bad_release_metadata(tmp_path, monkeypatch, fault):
    run = load_script("run")
    config = release_config(run)
    if fault == "version":
        config["version"] = "0.17.0rc2"
    elif fault == "hash":
        config["files"][run.WHEEL] = "incorrect"
    elif fault == "source-count":
        config["source_cases"]["p800-kunlunxin"] = False
    else:
        config["source_commit"] = "not a commit"
    (tmp_path / "release-metadata.json").write_text(json.dumps(config))
    monkeypatch.setattr(run, "KIT", tmp_path)
    with pytest.raises(RuntimeError):
        run.configure()


@pytest.mark.parametrize("profile", ["p800-kunlunxin", "p800-kunlunxin-gems5"])
def test_bad_wheel_never_installs_and_saves_failure(tmp_path, monkeypatch, profile):
    installed = load_script("installed_checks")
    (tmp_path / "release-metadata.json").write_text(json.dumps({
        "version": "0.17.0rc3", "files": {installed.WHEEL: "0" * 64}}))
    (tmp_path / installed.WHEEL).write_bytes(b"invalid wheel")
    monkeypatch.setattr(installed, "__file__", str(tmp_path / "installed_checks.py"))
    monkeypatch.setattr(sys, "argv", ["installed_checks.py", "--profile", profile,
                                    "--qual", str(tmp_path), "--out", str(tmp_path),
                                    "--disposable"])
    def forbidden(*args, **kwargs):
        pytest.fail("A wrong wheel must fail before running any subprocess")
    monkeypatch.setattr(installed.subprocess, "Popen", forbidden)
    assert installed.main() == 1
    summary = json.loads((tmp_path / "installed-summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["cleanup"] == "not-installed"
    assert "Wheel SHA256 mismatch" in summary["errors"][0]
