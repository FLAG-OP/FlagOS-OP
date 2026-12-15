"""Exercise actual example CLIs with controlled stage outcomes, without hardware."""
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ("sdpa", "sdpa_math", "embedding")
STAGES = ("kernel", "op", "framework")
HARNESS = r'''
import importlib.util
import runpy
import sys
import types

operator, failed_stage, outcome = sys.argv[1:]
sys.argv = [f"ops/{operator}/example.py", "sentinel-profile"]
seen = []
def load_profile(value):
    assert value == "sentinel-profile", value
    seen.append(value)
    return types.SimpleNamespace(name=value, summary=lambda: value,
                                 torch_device="cpu", default_impl="triton", vendor="test")
module = types.ModuleType("_profile")
module.load_profile = load_profile
sys.modules["_profile"] = module

class StageLoader:
    def __init__(self, stage):
        self.stage = stage
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        def run(profile):
            assert profile.name == "sentinel-profile"
            if self.stage != failed_stage:
                return {"ok": True, "count": 1}
            if outcome == "exception":
                raise RuntimeError("sentinel-stage-error")
            return {"dict-false": {"ok": False}, "false": False,
                    "missing-ok": {"count": 1}, "none": None,
                    "true": True}[outcome]
        module.run = run

original = importlib.util.spec_from_file_location
def specification(name, location, *args, **kwargs):
    if "/test/" in str(location):
        stage = str(location).split("/")[-1].removesuffix("_level.py")
        return importlib.util.spec_from_loader(name, StageLoader(stage))
    return original(name, location, *args, **kwargs)
importlib.util.spec_from_file_location = specification
runpy.run_path(f"ops/{operator}/example.py", run_name="__main__")
assert seen == ["sentinel-profile"], seen
'''


def invoke(operator, stage="", outcome="true"):
    return subprocess.run([sys.executable, "-B", "-c", HARNESS, operator, stage, outcome],
                          cwd=ROOT, capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize("operator", EXAMPLES)
def test_successful_cli_preserves_positional_profile_and_three_stages(operator):
    result = invoke(operator)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("=> PASS") == 3
    assert "三层全绿" in result.stdout or "three levels passed" in result.stdout


@pytest.mark.parametrize("operator", EXAMPLES)
@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("outcome", ("dict-false", "false", "missing-ok", "none", "exception"))
def test_failed_or_exceptional_stage_never_reports_overall_success(operator, stage, outcome):
    result = invoke(operator, stage, outcome)
    assert result.returncode != 0
    assert "三层全绿" not in result.stdout
    assert "three levels passed" not in result.stdout
    if outcome == "exception":
        assert "sentinel-stage-error" in result.stderr
    else:
        assert "=> FAIL" in result.stdout
        assert "存在失败层级" in result.stderr


@pytest.mark.parametrize("operator", EXAMPLES)
@pytest.mark.parametrize("stage", STAGES)
def test_boolean_success_remains_supported(operator, stage):
    result = invoke(operator, stage, "true")
    assert result.returncode == 0, result.stderr
