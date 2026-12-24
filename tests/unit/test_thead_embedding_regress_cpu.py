"""CPU checks for the thead-ppu embedding regression probe reference (issue #87)."""
import importlib.util
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

PROBE = Path(__file__).resolve().parents[2] / "probes" / "thead_ppu_embedding_regress.py"


def load_probe():
    spec = importlib.util.spec_from_file_location("thead_embedding_regress", PROBE)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_cpu_reference_scales_by_inverse_frequency_and_zeroes_padding():
    mod = load_probe()
    ids = torch.tensor([[1, 1, 3], [2, 0, 4]])
    out, grad = mod._cpu_reference(ids)
    assert out.shape == (2, 3, 16) and grad.shape == (32, 16)
    # grad_output=ones: each gathered row accumulates its count, then
    # scale_grad_by_freq multiplies by the inverse frequency -> 1.0 exactly.
    counts = torch.bincount(ids.flatten(), minlength=32)
    for row in range(32):
        if row == 0:
            assert (grad[row] == 0).all()
        elif counts[row] > 0:
            torch.testing.assert_close(grad[row], torch.full((16,), 1.0))
        else:
            assert (grad[row] == 0).all()


def test_probe_cpu_reference_weight_is_deterministic():
    mod = load_probe()
    weight = mod._weight_cpu()
    values = [math.sin(i * 0.37 + 0.19) * 0.1 for i in range(32 * 16)]
    torch.testing.assert_close(weight, torch.tensor(values).reshape(32, 16))


def test_probe_report_schema():
    mod = load_probe()
    report = mod._report("backward_engine", True, "max_diff=0.000e+00")
    assert report == {"item": "backward_engine", "ok": True, "detail": "max_diff=0.000e+00"}
