# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
# Based on Dashener2 PR #62, ffb04d32fd4266085dc5ed42a5ddce1d97d80424.
# PPU adaptation: masked 256-lane tiles; scalar buffer preserves dtype ABI.
# Dashener2 <dashen272@outlook.com>
import torch
import triton
import triton.language as tl

from ..validation import validate

PLATFORM = "thead-ppu"


@triton.jit
def _scatter(Dst, Index, Src, Value, N: tl.constexpr,
             SHAPE: tl.constexpr, DS: tl.constexpr, IS: tl.constexpr,
             SS: tl.constexpr, DIM: tl.constexpr, LIMIT: tl.constexpr,
             TENSOR_SRC: tl.constexpr, BLOCK: tl.constexpr, START: tl.constexpr = 0):
    linear = START + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < N
    rest = linear.to(tl.int64)
    io = tl.full((BLOCK,), 0, tl.int64)
    so = tl.full((BLOCK,), 0, tl.int64)
    do = tl.full((BLOCK,), 0, tl.int64)
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = rest % SHAPE.value[d]
        rest = rest // SHAPE.value[d]
        io += coord * IS.value[d]
        if TENSOR_SRC:
            so += coord * SS.value[d]
        if d != DIM:
            do += coord * DS.value[d]
    idx = tl.load(Index + io, mask, other=0)
    valid = (idx >= 0) & (idx < LIMIT)
    tl.device_assert((~mask) | valid, "scatter_: index out of bounds")
    if TENSOR_SRC:
        value = tl.load(Src + so, mask, other=0)
    else:
        value = tl.load(Value)
    tl.store(Dst + do + idx * DS.value[DIM], value, mask & valid)


def scatter_triton(self, dim, index, src, *, _increment_version=True):
    """Inference scatter; src is a Tensor or scalar. Returns the same tensor.

    Duplicate tensor-source indices have an unspecified winning write, as in
    native scatter_. Bounds assertions are enabled even without TRITON_DEBUG.
    """
    dim = validate(self, dim, index, src)
    if torch.are_deterministic_algorithms_enabled():
        raise NotImplementedError("scatter_: deterministic-algorithms mode unsupported")
    if index.numel() == 0:
        if _increment_version:
            torch.autograd.graph.increment_version(self)
        return self
    if self.device.type == "cpu":
        raise RuntimeError("scatter_triton requires an accelerator")
    # This backend is PPU-only, exposed through the vendor CUDA API. Use its
    # device context directly (the same context exported by torch_device_fn)
    # without importing/enabling the unrelated FlagGems operator collection.
    from common.thead import is_available
    if self.device.type != "cuda" or not is_available():
        raise RuntimeError("scatter_triton requires a T-head PPU")
    torch_device_fn = torch.cuda

    # Reject bounds before writes, avoiding device assertions poisoning PPU
    # state. This deliberately adds a reduction and host synchronization.
    if ((index < 0) | (index >= (self.shape or (1,))[dim])).any().item():
        raise RuntimeError("scatter_: index out of bounds")

    tensor_src = isinstance(src, torch.Tensor)
    if not tensor_src:
        # Native scalar conversion/overflow checks, without device allocation.
        src = torch.scalar_tensor(src, dtype=self.dtype).to(self.device)
    shape = tuple(index.shape) or (1,)
    ds = tuple(self.stride()) or (1,)
    ss = (tuple(src.stride()) or (1,)) if tensor_src else (0,) * len(shape)
    with torch_device_fn.device(self.device):
        args = (self, index, src if tensor_src else self, self if tensor_src else src,
                index.numel(), shape, ds, tuple(index.stride()) or (1,), ss,
                dim, (self.shape or (1,))[dim], tensor_src)
        block = 256
        _scatter[(triton.cdiv(index.numel(), block),)](*args, BLOCK=block, debug=True)
    if _increment_version:
        torch.autograd.graph.increment_version(self)
    return self
