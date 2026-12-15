"""Standalone report orchestration and archive integrity tests, no accelerator."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest


@pytest.fixture
def verifier():
    path = Path(__file__).resolve().parents[2] / "scripts" / "verify_installed.py"
    spec = importlib.util.spec_from_file_location("verify_installed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest():
    return {"profiles": [{"name": "test", "device_names": ["cuda"]}],
            "entries": [{"operator": "gelu", "schema": "gelu", "profile": "test"}]}


def test_wheel_content_matches_and_detects_tampering(verifier, tmp_path, monkeypatch):
    root = tmp_path / "installed"
    (root / "flagos_op").mkdir(parents=True)
    content = {"flagos_op/__init__.py": b"", "flagos_op/manifest.json": json.dumps(manifest()).encode(),
               "flagos_op/runtime.py": b"runtime = 1\n"}
    wheel = tmp_path / "candidate.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in content.items():
            archive.writestr(name, data)
            (root / name).write_bytes(data)
    monkeypatch.setattr(verifier.importlib.util, "find_spec", lambda _: SimpleNamespace(origin=str(root / "flagos_op/__init__.py")))
    actual, report = verifier.verify_wheel(wheel)
    assert actual == manifest()
    assert report["files_verified"] == 3
    assert len(report["sha256"]) == 64
    (root / "flagos_op/runtime.py").write_text("tampered")
    with pytest.raises(RuntimeError, match="differs"):
        verifier.verify_wheel(wheel)


@pytest.mark.parametrize("a,b,expected", [([1., [2.]], [1., [2.]], True),
    ([1.], [1., 2.], False), ([float('nan')], [0.], False),
    ([float('inf')], [float('inf')], False), ([1.], [2.], False)])
def test_output_comparison(verifier, a, b, expected):
    assert verifier.compare_outputs(a, b) is expected


def setup_run(verifier, tmp_path, monkeypatch, injected_output=1.):
    wheel = tmp_path / "candidate.whl"
    wheel.write_bytes(b"fake")
    monkeypatch.setattr(verifier, "verify_wheel", lambda _: (manifest(), {"sha256": "digest"}))
    calls = []
    def worker(payload):
        calls.append(payload)
        if payload["mode"] == "probe":
            return {"status": "passed", "profile": "test"}
        baseline = payload["mode"] == "baseline"
        return {"status": "passed", "outputs": {"gelu": {"output": [1. if baseline else injected_output], "median_ms": .1, "input_sha256": "fixed"}},
                "diagnostics": {"operators": {"gelu": {"hits": 0 if baseline else 6}}}}
    monkeypatch.setattr(verifier, "run_worker", worker)
    output = tmp_path / "report.json"
    return wheel, output, calls


def test_success_report_includes_required_modes_and_hits(verifier, tmp_path, monkeypatch):
    wheel, output, calls = setup_run(verifier, tmp_path, monkeypatch)
    assert verifier.main(["--wheel", str(wheel), "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["status"] == "passed"
    assert report["scope"] == "light-consumer-not-engine-c2"
    assert {c["mode"] for c in report["cases"]} == {"baseline", "only", "all", "context", "spawn"}
    assert all(c["output_match"] for c in report["cases"])
    assert all(c["hits"] > 0 for c in report["cases"] if c["mode"] != "baseline")
    assert calls[-1]["spawn"] is True


def test_numerical_mismatch_fails_report(verifier, tmp_path, monkeypatch):
    wheel, output, _ = setup_run(verifier, tmp_path, monkeypatch, injected_output=2.)
    assert verifier.main(["--wheel", str(wheel), "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["status"] == "failed"
    assert any(not c["output_match"] for c in report["cases"])


def test_missing_wheel_still_writes_failure_report(verifier, tmp_path):
    output = tmp_path / "result.json"
    assert verifier.main(["--wheel", str(tmp_path / "missing.whl"), "--output", str(output)]) == 1
    assert json.loads(output.read_text())["status"] == "failed"


def test_unknown_profile_fails_without_worker(verifier, tmp_path, monkeypatch):
    wheel, output, calls = setup_run(verifier, tmp_path, monkeypatch)
    assert verifier.main(["--wheel", str(wheel), "--output", str(output), "--profile", "unknown"]) == 1
    assert calls == []


def test_worker_clean_environment(verifier, monkeypatch):
    captured = {}
    def run(command, **kwargs):
        captured.update(command=command, **kwargs)
        return SimpleNamespace(stdout=verifier.MARKER + '{"status":"passed"}', stderr="", returncode=0)
    monkeypatch.setenv("PYTHONPATH", "/untrusted/source")
    monkeypatch.setattr(verifier.subprocess, "run", run)
    result = verifier.run_worker({"mode": "baseline"})
    assert result["status"] == "passed"
    assert "PYTHONPATH" not in captured["env"]
    assert captured["env"]["FLAGOS_OP_DISABLE"] == "1"
    assert "-I" in captured["command"]


def test_failed_profile_probe_runs_once(verifier, tmp_path, monkeypatch, capsys):
    wheel, output, calls = setup_run(verifier, tmp_path, monkeypatch)
    attempts = []
    def fail(payload):
        attempts.append(payload)
        return {"status": "failed", "error": "unsupported stack"}
    monkeypatch.setattr(verifier, "run_worker", fail)
    assert verifier.main(["--wheel", str(wheel), "--output", str(output)]) == 1
    assert attempts == [{"mode": "probe", "device": 0}]
    assert json.loads(output.read_text())["profile_probe"]["status"] == "failed"
    assert "unsupported stack" in json.loads(capsys.readouterr().out)["error"]


def test_tensor_shape_and_dtype_are_contract(verifier):
    reference = {"shape": [2, 1], "dtype": "torch.float32", "values": [1., 2.]}
    assert verifier.compare_outputs(reference, dict(reference))
    assert not verifier.compare_outputs(reference, {**reference, "shape": [1, 2]})
    assert not verifier.compare_outputs(reference, {**reference, "dtype": "torch.float16"})


@pytest.mark.parametrize("operator,schema", [("embedding", "embedding"), ("linear", "linear"),
    ("gelu", "gelu"), ("layer_norm", "layer_norm"), ("native_layer_norm", "native_layer_norm"),
    ("native_layer_norm", "native_layer_norm.out"), ("sdpa_math", "_scaled_dot_product_attention_math"),
    ("spmm", "_sparse_mm")])
def test_real_torch_consumers_and_fixed_inputs(verifier, monkeypatch, operator, schema):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    monkeypatch.setattr(torch, "randn", lambda *a, **k: pytest.fail("consumer used backend RNG"))
    entry = {"operator": operator, "schema": schema}
    first = verifier._consumer(torch, entry, "cpu", dense_reference=True)
    second = verifier._consumer(torch, entry, "cpu", dense_reference=True)
    assert first.input_sha256 == second.input_sha256
    actual = verifier._flatten(torch, first())
    assert verifier.compare_outputs(actual, verifier._flatten(torch, second()))
    if operator == "sdpa_math":
        assert [v["shape"] for v in actual] == [[1, 2, 4, 8], [1, 2, 4, 4]] + [[1, 2, 4, 8]] * 3
    if operator == "embedding":
        assert [v["shape"] for v in actual] == [[2, 3, 16], [32, 16]]
        assert actual[1]["values"][:32] == [0.] * 16 + [1.] * 16
    if schema == "native_layer_norm.out":
        assert [v["shape"] for v in actual] == [[2, 8], [2, 1], [2, 1]]
        assert all(v["dtype"] == "torch.float32" for v in actual)
    if operator == "spmm":
        # Validate CSR training-step output and both gradients against dense.
        sparse = verifier._consumer(torch, entry, "cpu", dense_reference=False)
        assert sparse.input_sha256 == first.input_sha256
        assert verifier.compare_outputs(actual, verifier._flatten(torch, sparse()))


def test_spawn_timeout_reaps_child_and_closes_queue(verifier, monkeypatch):
    import multiprocessing
    import queue
    events = []
    class FakeQueue:
        def get(self, timeout):
            raise queue.Empty()
        def close(self):
            events.append("queue-close")
        def join_thread(self):
            events.append("queue-join")
    class Process:
        pid = 123
        exitcode = None
        alive = True
        def start(self):
            events.append("start")
        def is_alive(self):
            return self.alive
        def terminate(self):
            self.alive = False
            events.append("terminate")
        def join(self, timeout=None):
            events.append("join")
        def close(self):
            events.append("process-close")
    monkeypatch.setattr(multiprocessing, "get_context", lambda _: SimpleNamespace(
        Queue=FakeQueue, Process=lambda **kw: Process()))
    with pytest.raises(TimeoutError):
        verifier._run_spawn({}, timeout=0)
    assert "terminate" in events and "join" in events
    assert events[-2:] == ["queue-close", "queue-join"]


def test_spawn_crash_before_queue_put_is_reported_promptly(verifier, monkeypatch):
    import multiprocessing
    import queue
    events = []
    class FakeQueue:
        def get(self, timeout):
            raise queue.Empty()
        def close(self):
            events.append("closed")
        def join_thread(self):
            pass
    process = SimpleNamespace(pid=1, exitcode=-6, start=lambda: None, is_alive=lambda: False,
                              join=lambda timeout=None: None, close=lambda: None)
    monkeypatch.setattr(multiprocessing, "get_context", lambda _: SimpleNamespace(
        Queue=FakeQueue, Process=lambda **kw: process))
    with pytest.raises(RuntimeError, match="exit -6"):
        verifier._run_spawn({})
    assert events == ["closed"]


def test_worker_prepares_all_inputs_before_enabling(verifier, monkeypatch):
    import sys
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    enabled = []
    diagnostics = {"attached": True, "profile": "cpu-test", "operators": {"gelu": {"hits": 0}}}
    original = verifier._consumer
    def prepare(*args, **kwargs):
        assert not enabled, "inputs allocated after registration"
        consumer = original(*args, **kwargs)
        def run():
            diagnostics["operators"]["gelu"]["hits"] += 1
            return consumer()
        run.input_sha256 = consumer.input_sha256
        return run
    monkeypatch.setattr(verifier, "_consumer", prepare)
    monkeypatch.setitem(sys.modules, "flag_gems", SimpleNamespace(
        __version__="test", only_enable=lambda **kw: enabled.append(True)))
    monkeypatch.setitem(sys.modules, "flagos_op", SimpleNamespace(status=lambda: diagnostics))
    result = verifier._worker({"mode": "only", "device": 0, "profile": {
        "name": "cpu-test", "device_names": ["cpu"]}, "entries": [{"operator": "gelu", "schema": "gelu"}]})
    assert result["status"] == "passed"
    assert result["outputs"]["gelu"]["input_sha256"]


def test_nonfinite_failure_writes_valid_json(verifier, tmp_path, monkeypatch):
    wheel, output, _ = setup_run(verifier, tmp_path, monkeypatch, injected_output=float("nan"))
    assert verifier.main(["--wheel", str(wheel), "--output", str(output)]) == 1
    text = output.read_text()
    assert "NaN" not in text
    assert json.loads(text)["errors"]
