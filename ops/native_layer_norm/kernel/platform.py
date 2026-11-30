"""native_layer_norm 多平台 facade（第二平台出现; ops/embedding/kernel/platform.py 范式）。

测试 / 脚本只认这里的中性 API, 平台差异收在各后端模块:

  - ``thead-ppu``      -> kernel/thead_ppu.py       (issue #55 首平台)
  - ``p800-kunlunxin`` -> kernel/p800_kunlunxin.py  (issue #64, 本轮)
"""
from __future__ import annotations

import importlib

_OP = "native_layer_norm"   # facade 所属算子（错误信息引用; 审阅 2026-12-03: {"title"} 曾为未定义名 → NameError）
PLATFORM_MODULES = {"thead-ppu": "thead_ppu", "p800-kunlunxin": "p800_kunlunxin"}

# A1 拦截 key: 两平台同为 AutogradCUDA（known-issues #19.3: inference_mode
# 零命中为平台边界; CUDA 基键分层见中央 configs/devices/*.yaml）
DISPATCH_KEYS = {"thead-ppu": "AutogradCUDA", "p800-kunlunxin": "AutogradCUDA"}


def get_backend(profile_name: str):
    """profile 名 → 平台 backend 模块（中性 API）。"""
    try:
        mod_name = PLATFORM_MODULES[profile_name]
    except KeyError:
        raise RuntimeError(
            f"{_OP} 不支持 profile={profile_name!r}, 已交付: "
            f"{sorted(PLATFORM_MODULES)}") from None
    return importlib.import_module(f".{mod_name}", __package__)


def synchronize(dev: str) -> None:
    import torch

    if str(dev).startswith("cuda"):
        torch.cuda.synchronize(torch.device(dev))
    else:
        raise RuntimeError(f"没有 {dev!r} 对应的 synchronize 实现")
