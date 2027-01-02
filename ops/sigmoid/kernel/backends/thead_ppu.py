"""PPU sigmoid: bounded programs avoid oversized compiler specializations."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn

# wt-2027-01-02-fix
# wt <liyanze1560495@hotmail.com>

PLATFORM = "thead-ppu"
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
BLOCK_SIZE = 1024


@triton.jit
def _sigmoid_ppu_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    value = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    result = 1.0 / (1.0 + tl.exp(-value))
    tl.store(y_ptr + offsets, result, mask=mask)


def sigmoid_ppu(x: torch.Tensor) -> torch.Tensor:
    """Preserve dtype/shape; copy noncontiguous inputs before a masked launch."""
    if x.device.type != "cuda" or getattr(runtime_device, "vendor_name", None) != "thead":
        raise RuntimeError("sigmoid PPU backend requires the thead CUDA-compatible runtime")
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"sigmoid PPU backend does not support {x.dtype}")
    source = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(source)
    if source.numel():
        grid = (triton.cdiv(source.numel(), BLOCK_SIZE),)
        with torch_device_fn.device(source.device):
            _sigmoid_ppu_kernel[grid](source, out, source.numel(),
                                      BLOCK=BLOCK_SIZE, num_warps=4)
    return out
