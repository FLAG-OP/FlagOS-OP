"""Source inventory and isolated execution contracts without accelerator access."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("source_checker", ROOT / "scripts/check_platform_source.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def test_visible_device_override_only_changes_the_temporary_copy(tmp_path):
    rel = Path("configs/devices/thead-ppu-c2.yaml")
    target = tmp_path / rel
    target.parent.mkdir(parents=True)
    target.write_bytes((ROOT / rel).read_bytes())
    before = checker.read(target)
    checker.select_device(tmp_path, "thead-ppu-c2", 0)
    assert checker.read(ROOT / rel) == before
    before["device"]["torch_device"] = "cuda:0"
    assert checker.read(target) == before
    with pytest.raises(ValueError):
        checker.select_device(tmp_path, "thead-ppu-c2", -1)


@pytest.mark.parametrize("family,count", [("ascend", 12), ("thead", 11), ("kunlunxin", 23), ("cambricon", 15), ("biren", 0), ("enflame", 0)])
def test_inventory_covers_platform_catalog(family, count):
    report = checker.inventory(ROOT, family)
    assert report["operator_count"] == count and report["repository_operator_count"] == 25
    assert len(set(report["operators"])) == count
    for case in report["cases"]:
        assert case["profile"] == case["historical_evidence"]["profile"]
        assert case["sha256"] and case["status"] == "planned"
    assert {c["operator"] for c in report["cases"]} == set(report["operators"])


@pytest.mark.parametrize("result,level,evidence,status", [
    ({"ok": True}, "op", "C1", "insufficient_evidence"),
    ({"ok": True}, "kernel", "C1", "insufficient_evidence"),
    ({"ok": True, "max_err": 0.0}, "kernel", "C1", "passed"),
    ({"ok": True, "intercepted_calls": 0}, "framework", "C2", "insufficient_evidence"),
    ({"ok": True, "intercepted_calls": 1}, "framework", "C1", "passed"),
    ({"ok": True, "intercepted_calls": 0}, "op", "C0", "semantic_only"),
    ({"ok": True, "skipped": True}, "kernel", "C1", "skipped"),
    (True, "kernel", "C1", "failed"), ({}, "kernel", "C1", "failed"),
])
def test_no_empty_or_skipped_pass(result, level, evidence, status):
    assert checker.judge(result, level, evidence)[0] == status


def test_generic_xmlir_device_needs_matching_inventory(monkeypatch):
    from types import SimpleNamespace
    import shutil
    api = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2,
                          current_device=lambda: 1, get_device_name=lambda *args: "GPU")
    torch = SimpleNamespace(cuda=api, __version__="2.9.0+cu129")
    gems = SimpleNamespace(__version__="5.0.0",
                           runtime=SimpleNamespace(device=SimpleNamespace(vendor_name="kunlunxin")))
    for name, obj in [("torch", torch), ("torch_xmlir", SimpleNamespace()), ("flag_gems", gems)]:
        monkeypatch.setitem(sys.modules, name, obj)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="Cannot confirm P800"):
        checker.probe(ROOT, "kunlunxin", "p800-kunlunxin-gems5")
    monkeypatch.setattr(shutil, "which", lambda name: "/mock/xpu-smi")
    rows = "\n".join(f"| {i} P800 OAM | 00000000:0{i}:00.0 |" for i in range(2))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=rows))
    result = checker.probe(ROOT, "kunlunxin", "p800-kunlunxin-gems5")
    assert result["model"] == "P800" and result["model_evidence"]["logical_device"] == 1


def test_plan_cli_does_not_import_torch(tmp_path):
    output = tmp_path / "plan.json"
    child = subprocess.run([sys.executable, "-c", "import runpy,sys; sys.argv="
                           +repr([str(ROOT / "scripts/check_platform_source.py"), "--family", "ascend", "--output", str(output)])
                           +"; runpy.run_path(sys.argv[0],run_name='__main__')"], capture_output=True, text=True)
    assert child.returncode == 0, child.stderr
    report = json.loads(output.read_text())
    assert report["status"] == "planned" and "environment" not in report
    code = ("import importlib.util,sys; "
            f"s=importlib.util.spec_from_file_location('check',{str(ROOT / 'scripts/check_platform_source.py')!r}); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "m.inventory(m.ROOT,'ascend'); assert 'torch' not in sys.modules")
    child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert child.returncode == 0, child.stderr


def test_existing_report_is_preserved(tmp_path):
    output = tmp_path / "old.json"
    output.write_text("original")
    child = subprocess.run([sys.executable, str(ROOT / "scripts/check_platform_source.py"),
                            "--family", "ascend", "--output", str(output)], capture_output=True)
    assert child.returncode != 0 and output.read_text() == "original"


def test_blocked_probe_never_runs_tests(tmp_path, monkeypatch):
    report = checker.inventory(ROOT, "ascend")
    calls = []
    def launch(payload, *args):
        calls.append(payload)
        return {"returncode": 1, "error": "wrong vendor"}
    monkeypatch.setattr(checker, "launch", launch)
    report = checker.execute(report, ROOT, "ascend910", 5, tmp_path / "blocked.json")
    assert len(calls) == 1 and calls[0]["probe"]
    assert report["status"] == "failed"
    assert all(c["status"] == ("blocked" if c["profile"] == "ascend910" else "not_selected") for c in report["cases"])


def test_reject_cross_platform_profile(tmp_path):
    with pytest.raises(ValueError, match="no registered"):
        checker.execute(checker.inventory(ROOT, "ascend"), ROOT, "cambricon", 1, tmp_path / "none.json")


def test_real_worker_reports_errors_and_timeout(tmp_path):
    root = tmp_path / "source"
    (root / "common").mkdir(parents=True)
    (root / "common/__init__.py").write_text("")
    (root / "common/device.py").write_text("def load_profile(name): return name\n")
    path = root / "ops/sample/test/kernel_level.py"
    path.parent.mkdir(parents=True)
    payload = {"root": str(root), "profile": "fake", "source": str(path.relative_to(root))}
    path.write_text("def run(profile): return {'ok': True, 'checks': 2, 'profile':profile}\n")
    result = checker.launch(payload, tmp_path, 10)
    assert result["returncode"] == 0 and result["result"]["checks"] == 2
    path.write_text("def run(profile): raise RuntimeError('real failure')\n")
    result = checker.launch(payload, tmp_path, 10)
    assert result["returncode"] != 0 and "real failure" in result["error"]
    path.write_text("def run(profile):\n import time\n time.sleep(10)\n")
    result = checker.launch(payload, tmp_path, .2)
    assert result["timed_out"] and result["returncode"] != 0


def test_real_worker_uses_local_backend_profile_but_selected_device(tmp_path):
    root = tmp_path / "source"
    (root / "common").mkdir(parents=True)
    (root / "common/__init__.py").write_text("")
    (root / "common/device.py").write_text("from types import SimpleNamespace\ndef load_profile(n): return SimpleNamespace(name=n,vendor='thead',torch_device='cuda:2')\n")
    path = root / "ops/sample/test/kernel_level.py"
    path.parent.mkdir(parents=True)
    (path.parents[1] / "_profile.py").write_text("from types import SimpleNamespace\ndef load_profile(n):\n assert n=='thead-ppu'\n return SimpleNamespace(name=n,vendor='thead',torch_device='cuda:6',default_impl='test_impl')\n")
    path.write_text("def run(p):\n assert p.torch_device=='cuda:2'\n assert p.default_impl=='test_impl'\n return {'ok':True,'checks':1}\n")
    result = checker.launch({"root": str(root), "profile": "thead-ppu-c2", "source": str(path.relative_to(root))}, tmp_path, 10)
    assert result["returncode"] == 0, result
    assert result["result"]["source_profile"] == "thead-ppu"
    assert result["result"]["selected_environment"] == "thead-ppu-c2"


def test_p800_source_worker_initializes_xmlir_and_selects_device(tmp_path):
    root = tmp_path / "source"
    (root / "common").mkdir(parents=True)
    (root / "common/__init__.py").write_text("")
    (root / "common/device.py").write_text(
        "from types import SimpleNamespace\n"
        "def load_profile(n): return SimpleNamespace(name=n,torch_device='cuda:2')\n")
    (root / "torch.py").write_text("from types import SimpleNamespace\ncuda=SimpleNamespace()\n")
    (root / "torch_xmlir.py").write_text(
        "import torch\ntorch.cuda.set_device=lambda d: setattr(torch.cuda, 'chosen', d)\n")
    path = root / "ops/sample/test/kernel_level.py"
    path.parent.mkdir(parents=True)
    path.write_text("import torch\nassert torch.cuda.chosen=='cuda:2'\ndef run(p): return {'ok':True}\n")
    result = checker.launch({"root": str(root), "profile": "p800-kunlunxin-gems5",
                             "family": "kunlunxin", "source": str(path.relative_to(root))},
                            tmp_path, 10)
    assert result["returncode"] == 0, result
    assert result["result"]["ok"] is True
