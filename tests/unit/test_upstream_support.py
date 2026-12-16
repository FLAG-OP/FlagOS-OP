"""Exercise isolated upstream probing, including crashes and real CPU view ops."""
import importlib.util
import json
from pathlib import Path
import signal
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("upstream_checker", ROOT / "scripts/check_upstream_support.py")
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


def test_pinned_inventory_keeps_source_and_execution_distinct():
    plan = checker.inventory(ROOT)
    assert len(plan["rows"]) == 67
    assert sum(r["probe_selected"] for r in plan["rows"]) == 5
    assert all(r["device_executable"] == "not-tested" for r in plan["rows"])
    attention = next(r for r in plan["rows"] if r["operator"] == "aten._scaled_dot_product_flash_attention")
    assert attention["source_status"] == "pinned-source-present"
    assert plan["source_commit"] in attention["source_evidence"]["implementation_url"]


def test_child_records_signal_and_stderr():
    result = checker.run_child([sys.executable, "-c",
        "import os, signal, sys; print('before crash', file=sys.stderr, flush=True); os.kill(os.getpid(), signal.SIGTERM)"], 5)
    assert result["status"] == "signal"
    assert result["signal"] == signal.SIGTERM
    assert "before crash" in result["stderr"]


def test_child_reaps_timeout():
    result = checker.run_child([sys.executable, "-c", "import time; time.sleep(60)"], .1)
    assert result["status"] == "timeout"
    assert result["returncode"] < 0


def test_child_environment_and_noise():
    code = ("import json, os; print('vendor logs'); print(" + repr(checker.MARKER) +
            "+json.dumps({'status':'passed','disabled':os.environ.get('FLAGOS_OP_DISABLE'),"
            "'pythonpath':os.environ.get('PYTHONPATH')}))")
    result = checker.run_child([sys.executable, "-c", code], 5)
    assert result["status"] == "passed"
    assert result["disabled"] == "1"
    assert result["pythonpath"] is None


@pytest.mark.parametrize("body,status", [("raise RuntimeError('vendor failure')", "process-error"),
                                       ("print('no marker')", "process-error"),
                                       ("print(" + repr(checker.MARKER + "[]") + ")", "invalid-result"),
                                       ("print(" + repr(checker.MARKER + "{broken") + ")", "invalid-result")])
def test_bad_child_results(body, status):
    assert checker.run_child([sys.executable, "-c", body], 5)["status"] == status


@pytest.mark.parametrize("operator", ["aten.t", "aten.split"])
def test_real_cpu_native_views(operator):
    pytest.importorskip("torch")
    result = checker.run_child([sys.executable, "-I", str(ROOT / "scripts/check_upstream_support.py"),
                               "--worker", operator, "native", "--platform", "cpu", "--device", "cpu"], 30)
    assert result["status"] == "passed", result
    assert result["output_match"]
    assert result["dispatch_source"] == "unknown"
    assert result["environment"]["hardware_validated"] is False


def test_plan_cli(tmp_path):
    output = tmp_path / "plan.json"
    assert checker.main(["--plan-only", "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["status"] == "plan-only"
    assert report["cases"] == []
    assert len(report["inventory"]["rows"]) == 67
