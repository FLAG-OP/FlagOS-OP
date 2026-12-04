"""Kunlunxin P800 GELU forward implementation for the FlagGems 5.0 stack.

This backend stays separate from the T-Head implementation because P800 uses
FlagGems ``pointwise_dynamic`` and its XPU libdevice requires the workaround
documented in ``docs/known-issues.md`` item 13.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.utils.pointwise_dynamic import (
    pointwise_dynamic,
)
from flag_gems.utils import tl_extra_shim

# wt-2026-12-04-fix
# wt <liyanze1560495@hotmail.com>
PLATFORM = "p800-kunlunxin-gems5"
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)
_erf = tl_extra_shim.erf


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _gelu_none_pointwise(x):
    x_fp32 = x.to(tl.float32)
    return 0.5 * x_fp32 * (1.0 + _erf(x_fp32 * 0.7071067811865476))


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _gelu_tanh_pointwise(x):
    x_fp32 = x.to(tl.float32)
    x_sq = x_fp32 * x_fp32
    inner = 0.7978845608028654 * x_fp32 * (1.0 + 0.044715 * x_sq)
    # known-issues item 13: avoid the XPU tanh shim.  The exp identity does
    # not form inf/inf at positive saturation and keeps fp32 intermediates.
    tanh_value = 1.0 - 2.0 / (tl.exp(2.0 * inner) + 1.0)
    return 0.5 * x_fp32 * (1.0 + tanh_value)


def _native_fallback(x: torch.Tensor, approximate: str) -> torch.Tensor:
    return torch.ops.aten.gelu.default.redispatch(
        _FALLBACK_KEYSET, x, approximate=approximate
    )


def gelu_kunlunxin(
    x: torch.Tensor, approximate: str = "none",
) -> torch.Tensor:
    """P800 forward implementation of ``aten::gelu``.

    The self-built path covers strided fp16/bf16/fp32 tensors. Unsupported
    layouts and dtypes redispatch to ATen to preserve its errors and semantics.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"gelu expects a Tensor, got {type(x)!r}")
    if approximate not in ("none", "tanh"):
        raise RuntimeError("approximate argument must be either none or tanh.")
    if x.layout != torch.strided or x.dtype not in SUPPORTED_DTYPES:
        return _native_fallback(x, approximate)

    source = x if x.is_contiguous() else x.contiguous()
    if source.numel() == 0:
        return torch.empty_like(source)
    kernel = (_gelu_tanh_pointwise if approximate == "tanh"
              else _gelu_none_pointwise)
    with torch_device_fn.device(source.device):
        return kernel(source)
