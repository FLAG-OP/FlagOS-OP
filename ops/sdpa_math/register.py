# A1 注册: torch.library.Library("aten","IMPL") 接管
# aten::_scaled_dot_product_attention_math（SDPA 的 math 后端）。
#
# 本算子是 CompositeImplicitAutograd（torch 2.10 dispatch dump 实测:
# 所有 backend key 上登记的都是同一个 math composite）。因此:
#   1. 任意 backend key 的 Python impl 都能覆盖 composite（CPU /
#      AutogradCPU / PrivateUse1 / AutogradPrivateUse1 实测均可命中）；
#   2. F.sdpa 的 MATH 后端在 CPU 上会真正走到这里（op 层拦截证据），
#      而 torch_npu 把 F.sdpa 整体路由到 npu_fusion_attention、**从不
#      调用**本算子——NPU 上的消费方只能直调 torch.ops（framework 层
#      据此设计，证据 probes/native_semantics.py）。
# 3. 朴素函数注册会破坏 autograd（forward 含 Triton launch，输出无
#    grad_fn）——必须用 autograd.Function: forward=自研实现，
#    backward=fp32 数学梯度（含第二输出 attn_probs 的梯度）。
#
# wt <wangt635@ustc.edu.cn>
from __future__ import annotations

import json
import os

import torch

# C2 跨进程计数: EngineCore/Worker 子进程各写自己的 pid 分片文件
# （clone/register.py 同款; 主进程汇总 {base}.{pid} JSON）。
_COUNT_BASE = os.environ.get("A1_SDPA_MATH_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None


def _bump_count_file() -> None:
    if not COUNT_FILE:
        return
    counts = {}
    try:
        with open(COUNT_FILE) as f:
            counts = json.load(f)
    except (OSError, ValueError):
        pass
    counts["aten::_scaled_dot_product_attention_math"] = (
        counts.get("aten::_scaled_dot_product_attention_math", 0) + 1
    )
    with open(COUNT_FILE, "w") as f:
        json.dump(counts, f)

# wt 2026-10-07-fix 导入改三层链: 包态优先, 脚本态 fallback, 都失败
# （如 CI 无 triton）时降级为 torch 级+惰性加载——register_a1(impl=)
# 按需再取对应实现, 包化扫描（ops-packaging CI 门）不再被 triton
# 缺失阻断。triton/p800 各自的可用性在注册守卫里再探。
# # wt <wangt635@ustc.edu.cn>
try:  # Package-style import: ops.sdpa_math.register
    from .kernel.torch_level import sdpa_math_torch
    from .kernel.triton_level import PLATFORM, sdpa_math_triton
    from .kernel.p800_fast_level import sdpa_math_p800_fast
    from .kernel.thead_fast_level import sdpa_math_thead_fast
    from .reference import _softmax01, make_dropout_mask, sdpa_math_reference
except ImportError:  # Standalone import with OP_DIR on sys.path
    try:
        from kernel.torch_level import sdpa_math_torch
        from kernel.triton_level import PLATFORM, sdpa_math_triton
        from kernel.p800_fast_level import sdpa_math_p800_fast
        from kernel.thead_fast_level import sdpa_math_thead_fast
        from reference import _softmax01, make_dropout_mask, sdpa_math_reference
    except ImportError:
        # 无 triton 环境（CI 包化扫描等）: torch 级兜底, 其余惰性
        try:
            from .kernel.torch_level import sdpa_math_torch  # noqa: F811
            from .reference import _softmax01, make_dropout_mask, sdpa_math_reference  # noqa: F811
        except ImportError:
            from kernel.torch_level import sdpa_math_torch  # noqa: F811
            from reference import _softmax01, make_dropout_mask, sdpa_math_reference  # noqa: F811
        PLATFORM = "ascend910"
        sdpa_math_triton = None
        sdpa_math_p800_fast = None
        sdpa_math_thead_fast = None

_IMPLS = {
    "triton": sdpa_math_triton,
    "torch": sdpa_math_torch,
    "p800": sdpa_math_p800_fast,
    "thead": sdpa_math_thead_fast,
    "reference": sdpa_math_reference,
}


try:
    from .kernel.autograd import (
        SDPAMathFunction, forward as _shared_forward, _p800_fast_backward,
    )
except ImportError:
    from kernel.autograd import (
        SDPAMathFunction, forward as _shared_forward, _p800_fast_backward,
    )


def _fwd(impl, ctx, query, key, value, attn_mask, dropout_p, is_causal,
         dropout_mask, scale, enable_gqa):
    """Compatibility entry for existing source registration and probes."""
    return _shared_forward(_IMPLS[impl], impl, ctx, query, key, value,
                           attn_mask, dropout_p, is_causal, dropout_mask,
                           scale, enable_gqa)


class _SDPAMath_A1_Function(SDPAMathFunction):
    @staticmethod
    def forward(ctx, query, key, value, attn_mask, dropout_p, is_causal,
                dropout_mask, scale, enable_gqa):
        impl = getattr(_SDPAMath_A1_Function, "_impl", "triton")
        return _fwd(impl, ctx, query, key, value, attn_mask, dropout_p,
                    is_causal, dropout_mask, scale, enable_gqa)


def register_a1(dispatch_key: str = "AutogradPrivateUse1",
                counter: dict | None = None,
                impl: str | None = None):
    """接管 aten::_scaled_dot_product_attention_math（A1 路线）。

    dispatch_key: 平台 profile 提供（ascend910=AutogradPrivateUse1，
                  cpu=CPU；实测四个 key 均可覆盖该 composite）。
                  实际注册**成对的两个 key**（Autograd* + 纯设备 key），
                  原因（probes/native_semantics.py §6 实测）:
                    * 只注册 Autograd* → torch.inference_mode() 下不命中
                      （counter 不增），且反向时 torch 报
                      "an autograd kernel was not registered" 警告；
                    * 只注册纯设备 key → requires_grad 的调用先落
                      Autograd*（那里仍是原生 composite，本实现不被调用）
                      → 两键缺一不可。
    counter:      可选 dict，'n' 计数（op 层拦截验证）。
    impl:         "triton"（自研设备码，默认）| "torch"（ATen 组合）
                  | "p800"（vendor O/LSE + exact P）| "reference"。
                  缺省按环境推断。
    返回 lib 列表，调用方必须保持引用（否则注册被回收）。
    """
    _PAIRS = {
        "AutogradPrivateUse1": "PrivateUse1",
        "AutogradCPU": "CPU",
        "AutogradCUDA": "CUDA",
        "PrivateUse1": "AutogradPrivateUse1",
        "CPU": "AutogradCPU",
        "CUDA": "AutogradCUDA",
    }
    if dispatch_key in ("AutogradPrivateUse1", "PrivateUse1") and \
            not ((hasattr(torch, "npu") and torch.npu.is_available())
                 or (hasattr(torch, "mlu") and torch.mlu.is_available())):
        raise RuntimeError(
            f"register_a1 绑定 PLATFORM={PLATFORM!r}，dispatch_key="
            f"{dispatch_key!r} 需要 torch_npu 或 torch_mlu 可用环境。"
            f"CPU 侧请传 dispatch_key='CPU'（profile: cpu）。")
    if impl is None:
        impl = "triton" if (hasattr(torch, "npu")
                            and torch.npu.is_available()) else "torch"
    if impl not in _IMPLS:
        raise ValueError(f"未知 impl: {impl}（可选 {sorted(_IMPLS)}）")
    # 每次注册持一份 impl: 一个进程里常同时注册多个 key（如 npu 用 triton、
    # CPU 用 torch 供 gradcheck/F.sdpa 消费），共享类属性会互相覆盖。
    class _Fn(_SDPAMath_A1_Function):
        @staticmethod
        def forward(ctx, query, key, value, attn_mask, dropout_p,
                    is_causal, dropout_mask, scale, enable_gqa):
            return _fwd(impl, ctx, query, key, value, attn_mask, dropout_p,
                        is_causal, dropout_mask, scale, enable_gqa)

    keys = [dispatch_key]
    if dispatch_key in _PAIRS:
        keys.append(_PAIRS[dispatch_key])

    # dispatcher 可能省略 schema 默认值 → wrapper 先补齐再进 autograd.Function
    def impl_fn_(query, key, value, attn_mask=None, dropout_p=0.0,
                 is_causal=False, dropout_mask=None, scale=None,
                 enable_gqa=False):
        if counter is not None:
            counter["n"] += 1
        _bump_count_file()
        fn = _IMPLS[impl]
        if not torch.is_grad_enabled():
            # no_grad / inference_mode: 不建图，绕开 autograd.Function
            # （inference 张量不能 save_for_backward）
            return fn(query, key, value, attn_mask, dropout_p, is_causal,
                      dropout_mask, scale=scale, enable_gqa=enable_gqa)
        return _Fn.apply(
            query, key, value, attn_mask, dropout_p, is_causal, dropout_mask,
            scale, enable_gqa)

    libs = []
    for k in keys:
        lib = torch.library.Library("aten", "IMPL")
        lib.impl("_scaled_dot_product_attention_math", impl_fn_, k)
        libs.append(lib)
    return libs


def unhook_a1(libs) -> None:
    """torch.library 无官方撤销 API: 删除对象后注册仍在（实测 torch 2.10）。
    "恢复原生"验证须在注册前采集基线，或在未注册的独立进程进行。"""
    if isinstance(libs, list):
        for x in libs:
            del x
    del libs
