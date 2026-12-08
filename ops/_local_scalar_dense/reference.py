# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
# _local_scalar_dense 语义参考实现。
#
# 语义 (aten::_local_scalar_dense(Tensor self) -> Scalar):
#   item() 的底层原语；本环境对非空多元素输入提取首元素。
from __future__ import annotations

import torch


def _local_scalar_dense_reference(self):
    if not isinstance(self, torch.Tensor):
        raise TypeError("_local_scalar_dense expects a Tensor")
    return torch.ops.aten._local_scalar_dense.default(self)
