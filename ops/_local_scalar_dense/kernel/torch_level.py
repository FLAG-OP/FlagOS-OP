# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
# torch 级实现: 先搬到 CPU 再取标量（CPU item 为原生，避免自递归）。
from __future__ import annotations

import torch


def _local_scalar_dense_torch(self):
    if not isinstance(self, torch.Tensor):
        raise TypeError("_local_scalar_dense expects a Tensor")
    # Unlike item(), the low-level ATen primitive accepts nonempty tensors and
    # extracts the first element in the current vendor PyTorch. CPU dispatch
    # preserves that contract and the blocking copy synchronizes the stream.
    return torch.ops.aten._local_scalar_dense.default(self.cpu())
