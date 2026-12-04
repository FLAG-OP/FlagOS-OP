# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
# torch 级实现: 先按 stride 算所需存储，再 empty + as_strided。
#
# 不能调用 empty_strided 自身（递归）；用 torch.empty + as_strided 组合。
from __future__ import annotations

import torch


def _storage_needed(size, stride):
    """所需底层存储元素数: max offset + 1（非负 stride）。"""
    if any(s == 0 for s in size):
        return 0
    need = 1
    for s, k in zip(size, stride):
        need += (s - 1) * k
    return need


def empty_strided_torch(size, stride, *, dtype=None, layout=None,
                        device=None, pin_memory=None):
    if dtype is None:
        dtype = torch.get_default_dtype()
    if layout is None:
        layout = torch.strided
    size = tuple(size)
    stride = tuple(stride)
    if any(s < 0 for s in stride):
        raise RuntimeError("empty_strided does not support negative strides")
    # Validate sizes/strides and normalize them using native metadata handling.
    # Meta dispatch cannot re-enter our CUDA registration.
    meta = torch.empty_strided(size, stride, dtype=dtype, layout=layout, device="meta")
    size, stride = tuple(meta.shape), meta.stride()
    need = _storage_needed(size, stride)
    base = torch.empty(need, dtype=dtype, layout=layout, device=device,
                       pin_memory=pin_memory)
    # A fresh allocation must not retain autograd view identity: native
    # empty_strided permits a later detach_(), including noncontiguous layouts.
    # detach shares this allocation without copying or changing version zero.
    return base.as_strided(size, stride).detach()
