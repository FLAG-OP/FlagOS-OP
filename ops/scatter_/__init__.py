# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""In-place scatter (A1) with a platform-selectable kernel.

Device dependencies are loaded only when a platform is selected/invoked. The
same public entry serves Kunlunxin P800, Ascend 910 and T-head PPU.
"""
from .reference import scatter_reference
from .register import register_a1, resolve_platform, supported_platforms


def scatter_triton(*args, platform=None, **kwargs):
    """Direct Triton entry; ``platform`` defaults to auto-detection."""
    from .register import _kernel_module
    module = _kernel_module(resolve_platform(platform))
    return module.scatter_triton(*args, **kwargs)


__all__ = ["scatter_triton", "scatter_reference", "register_a1",
           "resolve_platform", "supported_platforms"]
