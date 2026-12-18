"""Generic GPU names require independently checked homogeneous P800 inventory."""
import json
from types import SimpleNamespace
import sys

import pytest

from flagos_op import hardware


def table(models=("P800 OAM", "P800 OAM")):
    return "\n".join(f"| {i} {name} N/A | 00000000:{i+3:02x}:00.0 N/A | 0 |"
                     for i, name in enumerate(models))


def fake_torch(count=1, selected=0, raw="GPU"):
    api = SimpleNamespace(get_device_name=lambda *a: raw, device_count=lambda: count,
                          current_device=lambda: selected, is_available=lambda: True)
    return SimpleNamespace(cuda=api)


def setup(monkeypatch, output=None):
    monkeypatch.setitem(sys.modules, "torch_xmlir", SimpleNamespace())
    monkeypatch.setattr(hardware.shutil, "which", lambda *a: "/usr/bin/xpu-smi")
    calls = []
    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(stdout=table() if output is None else output)
    monkeypatch.setattr(hardware.subprocess, "run", run)
    return calls


def test_homogeneous_inventory_proves_visible_generic_device(monkeypatch):
    calls = setup(monkeypatch)
    result = hardware.detect(fake_torch(), "kunlunxin", "cuda")
    assert result["model_name"] == "P800" and result["model_error"] is None
    assert result["model_evidence"]["logical_device"] == 0
    assert result["model_evidence"]["visible_count"] == 1
    assert hardware.valid_evidence(result)
    assert calls[0][0] == ["/usr/bin/xpu-smi"] and calls[0][1]["timeout"] == 5
    assert "pci" not in json.dumps(result) and "00000000" not in json.dumps(result)
    modified = json.loads(json.dumps(result))
    modified["model_evidence"]["inventory"][0]["model"] = "P100"
    assert not hardware.valid_evidence(modified)


@pytest.mark.parametrize("output", ["", table(("P800 OAM", "P100")),
                                    "| 0 GPU | malformed |", table()+"\n"+table()])
def test_unknown_mixed_or_duplicate_inventory_rejected(monkeypatch, output):
    setup(monkeypatch, output)
    result = hardware.detect(fake_torch(), "kunlunxin", "cuda")
    assert result["model_error"] and result["model_name"] == "GPU"


@pytest.mark.parametrize("count,selected", [(3, 0), (1, 1), (0, 0)])
def test_invalid_visibility_rejected(monkeypatch, count, selected):
    setup(monkeypatch)
    assert hardware.detect(fake_torch(count, selected), "kunlunxin", "cuda")["model_error"]


def test_generic_gpu_on_other_vendor_does_not_use_fallback(monkeypatch):
    calls = setup(monkeypatch)
    result = hardware.detect(fake_torch(), "nvidia", "cuda")
    assert result["model_name"] == "GPU" and not calls


def test_generic_gpu_without_vendor_extension_rejected(monkeypatch):
    setup(monkeypatch)
    monkeypatch.delitem(sys.modules, "torch_xmlir")
    assert hardware.detect(fake_torch(), "kunlunxin", "cuda")["model_error"]


def test_missing_inventory_command_rejected(monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(hardware.shutil, "which", lambda *a: None)
    assert hardware.detect(fake_torch(), "kunlunxin", "cuda")["model_error"]


def test_inventory_matches_archived_vendor_output():
    from pathlib import Path
    archived = Path(__file__).resolve().parents[2] / "ops/gelu/evidence/kunlunxin-p800-2026-12-17/env_snapshot.md"
    assert hardware.inventory(archived.read_text()) == [
        {"index": i, "model": "P800"} for i in range(4)]


def test_process_table_is_not_a_device_row():
    assert len(hardware.inventory(table()+"\n| Processes: |\n| 0 123 Python |")) == 2


def test_inventory_timeout_keeps_unknown_model(monkeypatch):
    setup(monkeypatch)
    def timeout(*args, **kwargs):
        raise hardware.subprocess.TimeoutExpired(args[0], 5)
    monkeypatch.setattr(hardware.subprocess, "run", timeout)
    result = hardware.detect(fake_torch(), "kunlunxin", "cuda")
    assert result["model_error"] and result["model_name"] == "GPU"
