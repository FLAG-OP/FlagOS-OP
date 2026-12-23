"""Cambricon Softmax: fused short rows and bounded-memory streaming long rows.

Uses the standard stable-softmax and vector-Jacobian formulas. The repository's
examples/softmax-fullstack is a structural reference, not a runtime dependency.
No native Softmax fallback. See reports/development.md for attribution.
"""
from collections import Counter, OrderedDict
import math
import os
import threading
import torch
import triton
import triton.language as tl

CALLS = Counter()
_LAUNCH_CACHE = OrderedDict()
_LAUNCH_LOCK = threading.RLock()


def _launch(kernel, grid, tensors, constants):
    # 复用已编译的启动器，减少每次进入 JIT 的 Python 分发成本。
    # 指针对齐也属于特化条件：切片的首地址不能套用另一种对齐的内核。
    # 只缓存编译对象，不保存输入/输出张量；最多 128 个配置。
    if os.environ.get('BISHE_SOFTMAX_JIT_CACHE', '1') == '0':
        return kernel[grid](*tensors, *constants, num_warps=4)
    key = (kernel, grid, tensors[0].device,
           tuple((t.dtype, t.data_ptr() % 16) for t in tensors), constants)
    with _LAUNCH_LOCK:
        compiled = _LAUNCH_CACHE.get(key)
    if compiled is None:
        compiled = kernel[grid](*tensors, *constants, num_warps=4)
        with _LAUNCH_LOCK:
            _LAUNCH_CACHE[key] = compiled
            if len(_LAUNCH_CACHE) > 128:
                _LAUNCH_CACHE.popitem(last=False)
        return
    compiled[(*grid, 1, 1)](*tensors, *constants)



@triton.jit
def _forward(X, Y, N: tl.constexpr, INNER: tl.constexpr,
             BLOCK: tl.constexpr, STREAM: tl.constexpr):
    # 把任意归一化维度表示成 [外部组数, N, 内部组数]，不需要转置复制。
    row = tl.program_id(0)
    base = (row // INNER) * N * INNER + row % INNER
    c = tl.arange(0, BLOCK)
    if not STREAM:
        x = tl.load(X + base + c * INNER, c < N, float('-inf')).to(tl.float32)
        # 先减最大值再取指数，避免有限大数导致指数溢出。
        e = tl.exp(x - tl.max(x, 0))
        y = e / tl.sum(e, 0)
        tl.store(Y + base + c * INNER, y, c < N)
    else:
        # 大行分三遍：最大值、指数和、写回；向量宽度固定，限制资源占用。
        maximum = float('-inf')
        for start in range(tl.cdiv(N, BLOCK)):
            j = start * BLOCK + c
            x = tl.load(X + base + j * INNER, j < N, float('-inf')).to(tl.float32)
            maximum = tl.maximum(maximum, tl.max(x, 0))
        denominator = 0.
        for start in range(tl.cdiv(N, BLOCK)):
            j = start * BLOCK + c
            x = tl.load(X + base + j * INNER, j < N, float('-inf')).to(tl.float32)
            denominator += tl.sum(tl.exp(x - maximum), 0)
        for start in range(tl.cdiv(N, BLOCK)):
            j = start * BLOCK + c
            x = tl.load(X + base + j * INNER, j < N, float('-inf')).to(tl.float32)
            tl.store(Y + base + j * INNER, tl.exp(x - maximum) / denominator, j < N)


@triton.jit
def _backward(G, Y, DX, N: tl.constexpr, INNER: tl.constexpr,
              BLOCK: tl.constexpr, STREAM: tl.constexpr):
    row = tl.program_id(0)
    base = (row // INNER) * N * INNER + row % INNER
    c = tl.arange(0, BLOCK)
    if not STREAM:
        y = tl.load(Y + base + c * INNER, c < N, 0.).to(tl.float32)
        g = tl.load(G + base + c * INNER, c < N, 0.).to(tl.float32)
        # 不构造 N×N 雅可比矩阵，直接计算梯度向量积。
        dot = tl.sum(y * g, 0)
        tl.store(DX + base + c * INNER, y * (g - dot), c < N)
    else:
        dot = 0.
        for start in range(tl.cdiv(N, BLOCK)):
            j = start * BLOCK + c
            y = tl.load(Y + base + j * INNER, j < N, 0.).to(tl.float32)
            g = tl.load(G + base + j * INNER, j < N, 0.).to(tl.float32)
            dot += tl.sum(y * g, 0)
        for start in range(tl.cdiv(N, BLOCK)):
            j = start * BLOCK + c
            y = tl.load(Y + base + j * INNER, j < N, 0.).to(tl.float32)
            g = tl.load(G + base + j * INNER, j < N, 0.).to(tl.float32)
            tl.store(DX + base + j * INNER, y * (g - dot), j < N)


def initialize_device(device='mlu'):
    if str(device).split(':')[0] != 'mlu':
        raise RuntimeError('This implementation targets Cambricon MLU; no CPU/native fallback')
    import torch_mlu  # noqa: F401
    return device


def canonical_dim(x, dim):
    rank = max(x.ndim, 1)
    if not isinstance(dim, int) or dim < -rank or dim >= rank:
        raise IndexError(f'dim {dim} out of range for tensor of dimension {x.ndim}')
    return dim % rank


def _check(x, dim):
    if x.device.type != 'mlu':
        raise RuntimeError('Softmax kernel requires an MLU tensor')
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise RuntimeError('Supported Softmax dtypes: FP32, FP16, BF16')
    return canonical_dim(x, dim)


def launch_config(n, strategy='auto'):
    if strategy not in ('auto', 'stream'):
        raise ValueError('strategy must be auto or stream')
    streaming = n > 4096 or strategy == 'stream'
    return (1024 if streaming else max(32, triton.next_power_of_2(n))), streaming


def forward(x, dim=-1, half_to_float=False, *, strategy='auto'):
    dim = _check(x, dim)
    if half_to_float and x.dtype != torch.float16:
        raise RuntimeError('half_to_float requires a float16 input')
    out_dtype = torch.float32 if half_to_float else x.dtype
    shape = x.shape
    # 连续输入不复制；非连续输入显式物化，保持输出为标准连续布局。
    with torch.mlu.device(x.device):
        source = x.contiguous()
        y = torch.empty(shape, device=x.device, dtype=out_dtype)
        if x.numel():
            n = x.shape[dim] if x.ndim else 1
            inner = math.prod(x.shape[dim + 1:]) if x.ndim else 1
            block, streaming = launch_config(n, strategy)
            _launch(_forward, (x.numel() // n,), (source, y), (n, inner, block, streaming))
    CALLS['forward'] += 1
    CALLS['stream_forward' if x.numel() and streaming else 'fused_forward'] += 1
    return y


def backward(grad, output, dim, input_dtype, *, strategy='auto'):
    dim = _check(output, dim)
    if grad.device != output.device or grad.shape != output.shape or grad.dtype != output.dtype:
        raise RuntimeError('grad and output must have equal shape, dtype and device')
    if input_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise RuntimeError('unsupported input dtype')
    if input_dtype != output.dtype and not (input_dtype == torch.float16 and output.dtype == torch.float32):
        raise RuntimeError('only float16 input supports float32 softmax output')
    with torch.mlu.device(output.device):
        g, y = grad.contiguous(), output.contiguous()
        dx = torch.empty(output.shape, device=output.device, dtype=input_dtype)
        if output.numel():
            n = output.shape[dim] if output.ndim else 1
            inner = math.prod(output.shape[dim + 1:]) if output.ndim else 1
            block, streaming = launch_config(n, strategy)
            _launch(_backward, (output.numel() // n,), (g, y, dx), (n, inner, block, streaming))
    CALLS['backward'] += 1
    return dx
