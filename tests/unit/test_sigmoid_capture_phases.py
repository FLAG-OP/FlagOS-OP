"""CPU regressions: capture attribution, raw preservation and strict acceptance."""
from __future__ import annotations

# wt-2027-01-02-fix
# wt <liyanze1560495@hotmail.com>

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from injection import sigmoid_evidence as phase

ROOT = Path(__file__).resolve().parents[2]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def marker(tmp_path, monkeypatch):
    path = tmp_path / "phase.json"
    monkeypatch.setenv("A1_SIGMOID_PHASE_FILE", str(path))
    monkeypatch.setenv("FLAGOS_C2_RUN_ID", "test-run")
    return path


def test_missing_marker_is_warmup_and_publication_is_atomic(marker):
    assert phase.current_phase() == "warmup"
    for value in ("warmup", "generation", "finished"):
        timestamp = phase.publish_phase(value)
        payload = json.loads(marker.read_text())
        assert payload["timestamp"] == timestamp
        assert payload["run_id"] == "test-run"
        assert phase.current_phase() == value
        assert list(marker.parent.iterdir()) == [marker]


@pytest.mark.parametrize("payload", ["broken", "[]", '{"phase":"generation","run_id":"foreign"}',
                                    '{"phase":"unknown","run_id":"test-run"}'])
def test_corrupt_and_foreign_markers_fail_closed(marker, payload):
    marker.write_text(payload)
    with pytest.raises((ValueError, TypeError)):
        phase.current_phase()


def test_phase_publication_rejects_missing_identity(marker, monkeypatch):
    monkeypatch.delenv("FLAGOS_C2_RUN_ID")
    with pytest.raises(ValueError):
        phase.publish_phase("generation")
    assert not marker.exists()


def test_sampler_preserves_math_and_separates_all_phases(marker, tmp_path, monkeypatch):
    import torch

    class Sampler:
        def forward(self, logits):
            return logits

    monkeypatch.setitem(sys.modules, "vllm.v1.sample.sampler", SimpleNamespace(Sampler=Sampler))
    monkeypatch.setenv("A1_SIGMOID_CONSUMER", "sampler_logits")
    path = tmp_path / "consumer.jsonl"
    monkeypatch.setenv("A1_SIGMOID_EVIDENCE_FILE", str(path))
    consumer = load("phase_consumer", "injection/a1_aten_ops.py")
    assert consumer.install_sigmoid_consumer()
    x = torch.tensor([[-2., 0., 3.]])
    expected = torch.sigmoid(x / 3.)
    for value in ("warmup", "generation", "finished"):
        phase.publish_phase(value)
        torch.testing.assert_close(Sampler().forward(x), expected)
        target = path if value == "generation" else Path(str(path) + "." + value + ".jsonl")
        records = [json.loads(line) for line in target.read_text().splitlines()]
        assert len(records) == 1
        assert records[0]["phase"] == value
        assert records[0]["run_id"] == "test-run"
    # Evidence write failure is visible, rather than silently becoming zero hits.
    monkeypatch.setenv("A1_SIGMOID_EVIDENCE_FILE", str(tmp_path / "missing" / "bad.jsonl"))
    with pytest.raises(OSError):
        Sampler().forward(x)


@pytest.mark.parametrize("fail", [False, True])
def test_runner_publishes_boundaries_and_finishes_on_error(marker, tmp_path, monkeypatch, fail):
    import torch

    class LLM:
        def __init__(self, **kwargs):
            assert phase.current_phase() == "warmup"

        def generate(self, *args):
            assert phase.current_phase() == "generation"
            if fail:
                raise RuntimeError("deliberate generation failure")
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2])])]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=lambda **k: k))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.delenv("A1_ENGINE_PROBE_OPS", raising=False)
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["runner", str(output), "fake-model"])
    runner = load("phase_runner", "tests/framework_level/_aten_runner.py")
    if fail:
        with pytest.raises(RuntimeError, match="deliberate"):
            runner.main()
        assert not output.exists()
    else:
        runner.main()
        result = json.loads(output.read_text())
        assert result["generation_finished_at"] == round(json.loads(marker.read_text())["timestamp"], 6)
        assert result["generation_started_at"] < result["generation_finished_at"]
    assert phase.current_phase() == "finished"


def test_durable_workspace_unique_and_parent_phase_not_inherited(marker, tmp_path, monkeypatch):
    harness = load("phase_harness", "tests/framework_level/_aten_harness.py")
    monkeypatch.setenv("FLAGOS_C2_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("FLAGOS_A1_OPS", "sigmoid")
    monkeypatch.setenv("A1_SIGMOID_PHASE_FILE", "stale-parent-marker")
    monkeypatch.setattr(harness, "ensure_model", lambda: "fake-model")
    captured = []

    def fake_run(cmd, *, check, env, cwd):
        captured.append(env)
        assert env["A1_SIGMOID_PHASE_FILE"] == env["A1_SIGMOID_EVIDENCE_FILE"] + ".phase.json"
        Path(cmd[2]).write_text(json.dumps({"runner_pid": 1, "output_token_ids": [[1]],
                                          "generate_window": [1., 2.]}))

    monkeypatch.setattr(harness.subprocess, "run", fake_run)
    profile = SimpleNamespace(name="thead-ppu", dispatch_key="CUDA", visible_devices="0", framework={})
    first = harness.run_real_vllm(profile)
    second = harness.run_real_vllm(profile)
    assert first["artifact_dir"] != second["artifact_dir"]
    for result in (first, second):
        directory = Path(result["artifact_dir"])
        assert (directory / "base.json").exists()
        assert (directory / "inj.json").exists()
        assert (directory / "counts" / "base").is_dir()
    assert captured[0]["A1_SIGMOID_PHASE_FILE"] != captured[1]["A1_SIGMOID_PHASE_FILE"]
    assert "FLAGOS_A1_ATEN_INJECT" not in captured[0]
    assert captured[1]["FLAGOS_A1_ATEN_INJECT"] == "1"
