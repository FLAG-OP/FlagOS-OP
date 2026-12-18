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


def test_p800_explicit_probe_carries_profile_to_all_workers(verifier, tmp_path, monkeypatch):
    wheel, output, calls = setup_run(verifier, tmp_path, monkeypatch)
    config = manifest()
    profile = config["profiles"][0]
    profile["vendor_names"] = ["kunlunxin"]
    monkeypatch.setattr(verifier, "verify_wheel", lambda _: (config, {}))
    assert verifier.main(["--wheel", str(wheel), "--output", str(output),
                          "--profile", "test", "--device", "2"]) == 0
    assert calls[0]["mode"] == "probe"
    assert all(c["profile"] == profile and c["device"] == 2 for c in calls)


def test_p800_probe_initializes_xmlir_before_device_and_gems(verifier, monkeypatch):
    import builtins
    events = []
    torch = SimpleNamespace(__version__="test", cuda=SimpleNamespace(set_device=events.append))
    runtime = SimpleNamespace(status=lambda: {"attached": True, "profile": "p800-kunlunxin"})
    original = builtins.__import__

    def load(name, *args, **kwargs):
        if name in ("torch", "torch_xmlir", "flag_gems", "flagos_op"):
            events.append(name)
            return {"torch": torch, "flagos_op": runtime}.get(name, SimpleNamespace())
        return original(name, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", load)
        result = verifier._worker({"mode": "probe", "device": 2, "profile": {
            "device_names": ["cuda"], "vendor_names": ["kunlunxin"]}})
    assert result["status"] == "passed"
    assert events == ["torch", "torch_xmlir", 2, "flag_gems", "flagos_op"]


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


def test_measure_counts_consumer_hits_before_serialization(verifier, monkeypatch):
    torch = pytest.importorskip("torch")
    count = [0]
    def run():
        count[0] += 1
        return torch.ones(2)
    run.input_sha256 = "fixed"
    flatten = verifier._flatten
    def serialization(*args):
        count[0] += 100
        return flatten(*args)
    monkeypatch.setattr(verifier, "_flatten", serialization)
    result = verifier._measure(torch, run, "cpu", lambda: count[0])
    assert result["primary_hits"] == 6
    assert count[0] > result["primary_hits"]


@pytest.mark.parametrize("operator,schema", [("matmul", "matmul"), ("softmax", "softmax.int"),
    ("_softmax", "_softmax"), ("native_layer_norm", "native_layer_norm"),
    ("linear", "linear"), ("layer_norm", "layer_norm"), ("detach", "detach"),
    ("empty_strided", "empty_strided"), ("item", "item"),
    ("_local_scalar_dense", "_local_scalar_dense"), ("sdpa", "scaled_dot_product_attention")])
def test_paired_consumer_exercises_normal_and_inference_modes(verifier, monkeypatch, operator, schema):
    torch = pytest.importorskip("torch")
    overload = "int" if schema.endswith(".int") else "default"
    packet = getattr(torch.ops.aten, schema.split(".")[0])
    if operator in ("linear", "layer_norm"):
        packet, overload = torch.nn.functional, operator
    original = getattr(packet, overload)
    modes = []
    def invoke(*args, **kwargs):
        modes.append(torch.is_inference_mode_enabled())
        return original(*args, **kwargs)
    monkeypatch.setattr(packet, overload, invoke)
    fn = verifier._consumer(torch, {"operator": operator, "schema": schema, "registration": "paired"}, "cpu")
    fn()
    assert modes and all(not x for x in modes)
    modes.clear()
    fn.inference()
    assert modes and all(modes)


@pytest.mark.parametrize("op", ["type_as", "clone", "contiguous", "empty_like"])
def test_autograd_only_consumer_preserves_autograd_dispatch(verifier, monkeypatch, op):
    torch = pytest.importorskip("torch")
    packet = getattr(torch.ops.aten, op)
    native = packet.default
    modes = []
    def invoke(*args, **kwargs):
        modes.append(torch.is_inference_mode_enabled())
        return native(*args, **kwargs)
    monkeypatch.setattr(packet, "default", invoke)
    fn = verifier._consumer(torch, {"operator": op, "schema": op, "registration": "autograd"}, "cpu")
    fn()
    assert modes and not any(modes)
    assert not hasattr(fn, "inference")


@pytest.mark.parametrize("operator,schema", [("embedding", "embedding"), ("linear", "linear"),
    ("gelu", "gelu"), ("layer_norm", "layer_norm"), ("native_layer_norm", "native_layer_norm"),
    ("native_layer_norm", "native_layer_norm.out"), ("sdpa_math", "_scaled_dot_product_attention_math"),
    ("spmm", "_sparse_mm"), ("matmul", "matmul"), ("softmax", "softmax.int"),
    ("_softmax", "_softmax"), ("sdpa", "scaled_dot_product_attention"),
    ("efficient_attention", "_efficient_attention_forward"), ("_softmax", "_softmax.out"),
    *[(op, op) for op in ("type_as", "clone", "contiguous", "detach", "item", "_local_scalar_dense", "empty_strided", "empty_like")]])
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
    if operator == "detach":
        assert actual[1:] == [True, False]
    if operator == "empty_strided":
        assert actual[1] == [7, 1]
        assert actual[0]["values"] == [.25] * 12
    if operator == "empty_like":
        assert actual[1] == [1, 8]
        assert actual[0]["values"] == [.25] * 24


@pytest.mark.parametrize("op,schema", [("matmul", "matmul"), ("softmax", "softmax.int"),
    ("_softmax", "_softmax"), ("native_layer_norm", "native_layer_norm"),
    ("sdpa", "scaled_dot_product_attention")])
def test_added_consumers_match_native_cpu(verifier, op, schema):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    entry = {"operator": op, "schema": schema, "registration": "paired"}
    oracle = verifier._consumer(torch, entry, "cpu", True)
    native = verifier._consumer(torch, entry, "cpu", False)
    assert oracle.input_sha256 == native.input_sha256
    assert verifier.compare_outputs(verifier._flatten(torch, oracle()), verifier._flatten(torch, native()))


def test_efficient_oracle_exercises_six_outputs_and_rejects_bad_metadata(verifier, monkeypatch):
    torch = pytest.importorskip("torch")
    entry = {"operator": "efficient_attention", "schema": "_efficient_attention_forward"}
    oracle = verifier._consumer(torch, entry, "cpu", True)
    out = oracle()
    assert len(out) == 6 and out[0].shape == (1, 4, 2, 8)
    assert out[1].shape == (1, 2, 4) and out[-2:] == (4, 4)
    assert oracle.reference_kind == "cpu-float64-math-forward"
    def fused(q, k, v, *args):
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) / (8 ** .5)
        return ((scores.softmax(-1) @ v.transpose(1, 2)).transpose(1, 2),
                scores.logsumexp(-1), torch.tensor(123), torch.tensor(999), 4, 4)
    monkeypatch.setattr(torch.ops.aten._efficient_attention_forward, "default", fused)
    consumer = verifier._consumer(torch, entry, "cpu", False)
    assert verifier.compare_outputs(verifier._flatten(torch, out), verifier._flatten(torch, consumer()))
    monkeypatch.setattr(torch.ops.aten._efficient_attention_forward, "default", lambda *args: (*out[:2], torch.tensor(1.), torch.tensor(0), 4, 4))
    with pytest.raises(RuntimeError, match="Philox"):
        consumer()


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
