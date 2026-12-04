# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""PPU identity checks for CUDA-compatible foundation operator registration."""
import torch


def is_available():
    # CUDA availability alone also matches NVIDIA and XMLIR. Probe the actual
    # selected device; no FlagGems import or process-wide registration is needed.
    return (torch.cuda.is_available()
            and "PPU" in torch.cuda.get_device_name(torch.cuda.current_device()))


def check_dispatch_key(dispatch_key):
    # Keep native autograd / ADInplaceOrView wrappers above our backend kernel.
    if dispatch_key != "CUDA":
        raise ValueError("thead-ppu foundation operators require the CUDA backend key")
