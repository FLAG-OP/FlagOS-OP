# 注册: 路线 A1（torch 算子替换 · aten 私有原语宿主）。
#
# _softmax 是 softmax 的私有原语（公开 API 的内部落点）。
# thead-ppu 注册 key = **基键 CUDA**（与 ops/softmax 同分层口径: 委托型
# 注册在 autograd 节点之下, 原生 backward 保留、inference_mode 拦截;
# scripts/smoke_dispatch_key.py 三口径 7/7 实测）。
#
# 与公开 softmax 的注册边界（issue #55 要求记录）:
#   - ops/softmax 注册 aten::softmax（公开 API 面）;
#   - 本目录注册 aten::_softmax（原语面）——两注册互不遮蔽（不同算子名）;
#   - 公开调用链: F.softmax → aten::softmax（ops/softmax 实现）→ 内部
#     原生落点 aten::_softmax（本实现, 委托原生）。钉选/计数按两个注册
#     分别归因, 不混算。
#
# autograd: 委托原生——SoftmaxBackward 原生节点随基键注册自动保留。
from __future__ import annotations

import importlib.util
import json
import os

import torch

CALL_COUNT = {"_softmax": 0}
_COUNT_BASE = os.environ.get("A1_SOFTMAX_PRIVATE_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None

_KERNEL = None          # 注册时绑定的平台 backend 模块（中性 API）
_PLATFORM = None

def _load_kernel():
    """_KERNEL 未注册时的兜底（单元测试直调 backward 场景 → thead 模块）。"""
    if _KERNEL is not None:
        return _KERNEL
    try:
        from .kernel import thead_ppu as _m
    except ImportError:
        from kernel import thead_ppu as _m
    return _m



def _bump() -> None:
    CALL_COUNT["_softmax"] = CALL_COUNT.get("_softmax", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["_softmax"] = counts.get("_softmax", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


try:  # 包态: ops._softmax.kernel.*
    from .kernel import platform as _platform_mod
    from .kernel import p800_kunlunxin as _p800
    from .kernel import thead_ppu as _thead
except ImportError:  # 脚本态: OP_DIR 在 sys.path（injection 同款）
    from kernel import platform as _platform_mod
    from kernel import p800_kunlunxin as _p800
    from kernel import thead_ppu as _thead

_BACKENDS = {"thead-ppu": _thead, "p800-kunlunxin": _p800}

# AutogradCUDA/CUDA 双候选（XMLIR 伪装 CUDA / PPU CUDA 兼容层）进程级缓存——
# 栈身份进程内不变（T1 教训: 无缓存的 find_spec 路由 80-100µs/调用）。
_CUDA_IMPL = None


def _cuda_backend():
    global _CUDA_IMPL
    if _CUDA_IMPL is not None:
        return _CUDA_IMPL
    if importlib.util.find_spec("torch_xmlir") is not None:
        try:
            import torch_xmlir  # noqa: F401

            _CUDA_IMPL = _p800
            return _CUDA_IMPL
        except Exception:
            pass
    if _thead._has_ppu_stack():
        _CUDA_IMPL = _thead
        return _CUDA_IMPL
    raise RuntimeError(
        "AutogradCUDA/CUDA 需要 torch_xmlir（P800）或 PPU 栈（thead），"
        "当前环境两者皆无（或显式传 platform=）")


def _backend_for(dispatch_key: str | None, platform=None):
    if platform is not None:
        if platform not in _BACKENDS:
            raise RuntimeError(
                f"未知 platform={platform!r}; 已支持: {sorted(_BACKENDS)}")
        return _BACKENDS[platform]
    if dispatch_key in ("AutogradCUDA", "CUDA"):
        return _cuda_backend()
    raise RuntimeError(
        f"未知 dispatch_key={dispatch_key!r}; 已支持: AutogradCUDA/CUDA"
        "（或显式传 platform）")


def _probe_ok(backend) -> bool:
    if not torch.cuda.is_available():
        return False
    if backend is _p800:
        return _p800._has_kunlunxin_stack()
    if backend is _thead:
        try:
            return any("PPU" in torch.cuda.get_device_name(i)
                       for i in range(torch.cuda.device_count()))
        except Exception:
            return False
    return False


class _SoftmaxPrimFn(torch.autograd.Function):
    """原生 forward（CUDA redispatch）+ 标准解析反向（输出保存复用）。

    dX = Y ⊙ (g − (Y⊙g).sum(dim, keepdim)); h2f=True 时输出 fp32,
    梯度在 fp32 域计算后落回输入 dtype（ATen 语义）。"""

    @staticmethod
    def forward(ctx, self, dim, half_to_float):
        out = _load_kernel()._softmax(self, dim, half_to_float)
        ctx.dim = dim
        ctx.self_dtype = self.dtype
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, g):
        (out,) = ctx.saved_tensors
        with torch.no_grad():
            inner = (out * g).sum(dim=ctx.dim, keepdim=True)
            grad_self = out * (g - inner)
            if grad_self.dtype != ctx.self_dtype:
                grad_self = grad_self.to(ctx.self_dtype)
        return grad_self, None, None


def _softmax_aten(self, dim, half_to_float=False):
    """aten::_softmax(Tensor self, int dim, bool half_to_float=False)"""
    _bump()
    if torch.is_grad_enabled() and isinstance(self, torch.Tensor) \
            and self.requires_grad:
        return _SoftmaxPrimFn.apply(self, dim, half_to_float)
    try:
        from .kernel.thead_ppu import _softmax_ppu
    except ImportError:
        from kernel.thead_ppu import _softmax_ppu
    return _load_kernel()._softmax(self, dim, half_to_float)


def _softmax_direct_aten(self, dim, half_to_float, out):
    """CUDA **基键**直调 impl——``_softmax.out`` 重载形态（C2 注入专用;
    绑定与回环规避口径见 kernel._softmax_ppu_direct_out docstring;
    autocast 覆盖边界与 linear 基键口径同——仅用于 C2 注入子进程,
    生产注册仍 AutogradCUDA）。"""
    _bump()
    try:
        if _PLATFORM == "p800-kunlunxin":
            # 审阅 2026-12-03 第 1 点: 直调入口跟随选中的后端
            from .kernel.p800_kunlunxin import _softmax_p800_direct_out
            return _softmax_p800_direct_out(self, dim, half_to_float, out)
        from .kernel.thead_ppu import _softmax_ppu_direct_out
    except ImportError:
        from kernel.thead_ppu import _softmax_ppu_direct_out
    return _softmax_ppu_direct_out(self, dim, half_to_float, out)


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 _softmax 到 aten；Library 必须保持引用。"""
    global _LIB, _KERNEL, _PLATFORM
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={backend!r} 需要可用的 PPU 设备（thead-ppu）")
    # 基键 CUDA → 直调 impl（C2 注入口径; 其余键 → 生产 impl）
    base_fn = _softmax_direct_aten if dispatch_key == "CUDA" \
        else _softmax_aten
    fn = base_fn
    _KERNEL, _PLATFORM = backend, backend.PLATFORM
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return base_fn(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    # ⚠️ 基键（C2 注入）只绑 ``_softmax.out`` 重载（native_layer_norm.out
    # 同款口径）: ``.default`` 无法经 Library.impl 单独绑定, 裸名绑定又
    # 会连 ``.default`` 一并拦截致回环——故 ``.default`` 保持原生消费,
    # 成对计数经 ops.softmax 直调显式走 ``.out``。生产（AutogradCUDA）
    # 保持历史裸名绑定不变。
    overload = "_softmax.out" if dispatch_key == "CUDA" else "_softmax"
    _LIB.impl(overload, fn, dispatch_key)
    return _LIB
