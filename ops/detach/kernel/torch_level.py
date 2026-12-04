# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
# torch 级实现: redispatch 到 CompositeExplicitAutograd（避免注册后自递归）。
from __future__ import annotations

import torch

_CE = torch._C.DispatchKeySet(torch._C.DispatchKey.CompositeExplicitAutograd)


def detach_torch(self, *, _backend_entry=False):
    if _backend_entry:
        # The native ADInplaceOrView wrapper above CUDA will establish shared
        # version counters. Re-entering detach here would recurse into CUDA.
        return torch.ops.aten.detach.default.redispatch(_CE, self)
    # Direct callers need the native wrapper as well as shared storage.
    return self.detach()
