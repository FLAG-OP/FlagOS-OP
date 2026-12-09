"""Two-pass FP32 LayerNorm with explicit padding for P800 tail safety.

No native LayerNorm fallback. Noncontiguous inputs are materialized before launch.
The backward computes dx and affine gradients in Triton, without atomics.
"""
import math
import os
from collections import Counter

import torch
import triton
import triton.language as tl

CALLS = Counter()

# 中文说明：这是昆仑芯兼容版本。先读 mlu_level.py 的 _forward 更容易。
# 本版本先真正分配补齐后的内存，再运行内核，以兼容已测试的 XPU 编译器。
# N 是真实行宽，BLOCK 是补齐宽度；求平均时必须除以 N，而不是 BLOCK。


@triton.jit
def _forward(X, W, B, Y, MEAN, RSTD, N: tl.constexpr, EPS: tl.constexpr,
             BLOCK: tl.constexpr):
    # 一个 program 负责一行：加载 -> 均值 -> 方差 -> 归一化与仿射 -> 写回。
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * BLOCK + cols).to(tl.float32)
    mean = tl.sum(x, 0) / N
    centered = tl.where(cols < N, x - mean, 0.0)
    variance = tl.sum(centered * centered, 0) / N
    rstd = tl.rsqrt(variance + EPS)
    w = tl.load(W + cols).to(tl.float32)
    b = tl.load(B + cols).to(tl.float32)
    y = centered * rstd * w + b
    tl.store(Y + row * BLOCK + cols, y)
    tl.store(MEAN + row, mean)
    tl.store(RSTD + row, rstd)


@triton.jit
def _backward_rows(X, DY, W, MEAN, RSTD, DX, GW, GB,
                   N: tl.constexpr, BLOCK: tl.constexpr, M_PAD: tl.constexpr):
    # 每行计算 dx，同时保存该行对 weight、bias 梯度的贡献。
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * BLOCK + col).to(tl.float32)
    dy = tl.load(DY + row * BLOCK + col).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    mean = tl.load(MEAN + row).to(tl.float32)
    rstd = tl.load(RSTD + row).to(tl.float32)
    xhat = tl.where(col < N, (x - mean) * rstd, 0.)
    weighted = dy * w
    s1 = tl.sum(weighted, 0) / N
    s2 = tl.sum(weighted * xhat, 0) / N
    dx = (weighted - s1 - xhat * s2) * rstd
    tl.store(DX + row * BLOCK + col, dx)
    # 梯度贡献按“列在前、行在后”存放，便于下一步连续读取同一列的多行。
    tl.store(GW + col * M_PAD + row, dy * xhat)
    tl.store(GB + col * M_PAD + row, dy)


@triton.jit
def _backward_affine(GW, GB, DW, DB, M_PAD: tl.constexpr, BLOCK: tl.constexpr,
                     TILE: tl.constexpr):
    # 将同一列的所有行贡献相加，得到 dweight 和 dbias；填充行贡献为零。
    col = tl.program_id(0)
    rows = tl.arange(0, M_PAD)
    offsets = col * M_PAD + rows
    tl.store(DW + col, tl.sum(tl.load(GW + offsets), 0))
    tl.store(DB + col, tl.sum(tl.load(GB + offsets), 0))


def _validate(x, shape, weight, bias, *, allow_empty_norm=False, allow_mixed=False):
    # 检查归一化维度、输入精度、参数形状与设备；整理成 m 行、n 列。
    shape = tuple(shape)
    if not shape or any(d < 0 if allow_empty_norm else d <= 0 for d in shape):
        raise RuntimeError("normalized_shape must contain positive dimensions")
    if len(shape) > x.ndim or tuple(x.shape[-len(shape):]) != shape:
        raise RuntimeError("input trailing dimensions must match normalized_shape")
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise RuntimeError("supported input dtypes: float32, float16, bfloat16")
    parameters = [p for p in (weight, bias) if p is not None]
    mixed = any(p.dtype != x.dtype for p in parameters)
    mixed_valid = (allow_mixed and x.dtype in (torch.float16, torch.bfloat16)
                   and all(p.dtype == torch.float32 for p in parameters))
    for parameter in (weight, bias):
        if parameter is not None:
            if tuple(parameter.shape) != shape or parameter.device != x.device:
                raise RuntimeError("affine shape/device mismatch")
            if mixed and not mixed_valid:
                raise RuntimeError("mixed affine dtype is not yet supported")
    n = math.prod(shape)
    m = math.prod(x.shape[:-len(shape)])
    return shape, n, m, max(128, triton.next_power_of_2(max(1, n)))


def _pad_rows(x, m, n, block, rows=None):
    # 真实创建零填充空间，再将有效数据拷贝进前 n 列。
    out = torch.zeros((m if rows is None else rows, block), device=x.device, dtype=x.dtype)
    out[:m, :n].copy_(x.reshape(m, n))
    return out


def _affine(parameter, x, n, block, default):
    out = torch.zeros((block,), device=x.device, dtype=x.dtype)
    if parameter is None:
        out[:n].fill_(default)
    else:
        out[:n].copy_(parameter.reshape(n))
    return out


def _context(x):
    if os.environ.get("BISHE_CUDA_BACKEND") == "ppu":
        return torch.cuda.device(x.device)
    from flag_gems.runtime import torch_device_fn
    return torch_device_fn.device(x.device)


def native_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    # 普通 Python 包装负责准备和启动；@triton.jit 函数负责设备上的计算。
    shape, n, m, block = _validate(x, normalized_shape, weight, bias)
    stat_shape = tuple(x.shape[:-len(shape)]) + (1,) * len(shape)
    mean = torch.empty((m,), device=x.device, dtype=x.dtype)
    rstd = torch.empty_like(mean)
    if m == 0:
        return torch.empty_like(x), mean.reshape(stat_shape), rstd.reshape(stat_shape)
    with _context(x):
        xp = _pad_rows(x, m, n, block)
        wp = _affine(weight, x, n, block, 1)
        bp = _affine(bias, x, n, block, 0)
        yp = torch.empty_like(xp)
        _forward[(m,)](xp, wp, bp, yp, mean, rstd, n, eps, block, num_warps=4)
    CALLS["forward"] += 1
    # 去掉补齐的列，恢复调用者原来的张量形状。
    return yp[:, :n].contiguous().reshape(x.shape), mean.reshape(stat_shape), rstd.reshape(stat_shape)


def native_layer_norm_backward(grad_out, x, normalized_shape, mean, rstd,
                               weight=None, bias=None, output_mask=(True, True, True)):
    shape, n, m, block = _validate(x, normalized_shape, weight, bias)
    want_dx, want_dw, want_db = output_mask
    if m == 0:
        return (torch.empty_like(x) if want_dx else None,
                torch.zeros_like(weight) if want_dw and weight is not None else None,
                torch.zeros_like(bias) if want_db and bias is not None else None)
    m_pad = max(128, triton.next_power_of_2(m))
    with _context(x):
        xp = _pad_rows(x, m, n, block)
        dyp = _pad_rows(grad_out, m, n, block)
        wp = _affine(weight, x, n, block, 1)
        dx = torch.empty_like(xp)
        gw = torch.zeros((block, m_pad), device=x.device, dtype=torch.float32)
        gb = torch.zeros_like(gw)
        _backward_rows[(m,)](xp, dyp, wp, mean.contiguous(), rstd.contiguous(), dx, gw, gb,
                             n, block, m_pad, num_warps=4)
        dw = db = None
        if (want_dw and weight is not None) or (want_db and bias is not None):
            dw = torch.empty((block,), device=x.device, dtype=x.dtype)
            db = torch.empty_like(dw)
            _backward_affine[(block,)](gw, gb, dw, db, m_pad, block, 32, num_warps=4)
    CALLS["backward"] += 1
    return (dx[:, :n].contiguous().reshape(x.shape) if want_dx else None,
            dw[:n].reshape(shape) if want_dw and weight is not None else None,
            db[:n].reshape(shape) if want_db and bias is not None else None)


class _LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shape, weight, bias, eps):
        y, mean, rstd = native_layer_norm(x, shape, weight, bias, eps)
        ctx.save_for_backward(x, mean, rstd, weight, bias)
        ctx.shape = shape
        return y

    @staticmethod
    def backward(ctx, dy):
        x, mean, rstd, weight, bias = ctx.saved_tensors
        mask = (ctx.needs_input_grad[0], ctx.needs_input_grad[2], ctx.needs_input_grad[3])
        dx, dw, db = native_layer_norm_backward(dy, x, ctx.shape, mean, rstd, weight, bias, mask)
        return dx, None, dw, db, None


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
    return _LayerNorm.apply(x, tuple(normalized_shape), weight, bias, eps)
