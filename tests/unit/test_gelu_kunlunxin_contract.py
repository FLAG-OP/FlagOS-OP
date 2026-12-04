"""CPU-only source contracts for the Kunlunxin GELU platform extension."""
from pathlib import Path

# wt-2026-12-04-fix
# wt <liyanze1560495@hotmail.com>

ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "ops/gelu/kernel/kunlunxin.py"
REGISTER = ROOT / "ops/gelu/register.py"
PROFILE = ROOT / "ops/gelu/_profile.py"


def test_kunlunxin_gelu_avoids_xpu_tanh_shim():
    source = KERNEL.read_text(encoding="utf-8")
    assert "tl_extra_shim.tanh" not in source
    assert "_tanh =" not in source
    assert "1.0 - 2.0 / (tl.exp(2.0 * inner) + 1.0)" in source
    assert "x_fp32 = x.to(tl.float32)" in source


def test_kunlunxin_gelu_is_explicitly_routed():
    register = REGISTER.read_text(encoding="utf-8")
    profile = PROFILE.read_text(encoding="utf-8")
    assert '"p800-kunlunxin-gems5": "kunlunxin"' in register
    assert '_ACTIVE_BACKEND == "kunlunxin"' in register
    assert 'vendor="kunlunxin"' in profile
