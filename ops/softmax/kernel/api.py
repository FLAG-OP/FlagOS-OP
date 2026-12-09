"""Public autograd API; ATen registration uses low-level forward/backward."""
import os

import torch
from .triton_level import CALLS


def initialize_device(device='mlu'):
    kind=str(device).split(':')[0]
    if kind=='mlu':
        import torch_mlu  # noqa: F401
    elif kind=='supa':
        import torch_br  # noqa: F401
    elif kind=='cuda':
        # P800 image exposes XPU through its CUDA-compatible torch_xmlir stack.
        if os.environ.get("BISHE_CUDA_BACKEND") == "ppu":
            if not torch.cuda.is_available() or not torch.cuda.get_device_name(device).startswith("PPU-"):
                raise RuntimeError("BISHE_CUDA_BACKEND=ppu requires a visible T-Head PPU")
        else:
            import flag_gems  # noqa: F401
    else:
        raise RuntimeError('Supported targets: Cambricon mlu, Kunlunxin cuda, Biren supa')
    return device


def _backend(x):
    if x.device.type=='mlu':
        from . import triton_level
        return triton_level
    if x.device.type=='cuda':
        from . import xpu_level
        return xpu_level
    if x.device.type=='supa':
        from . import biren_level
        return biren_level
    raise RuntimeError('No CPU/native Softmax fallback')


def _softmax(x,dim=-1,half_to_float=False,*,strategy='auto'):
    return _backend(x).forward(x,dim,half_to_float,strategy=strategy)


def _softmax_backward_data(grad,output,dim,input_dtype,*,strategy='auto'):
    return _backend(output).backward(grad,output,dim,input_dtype,strategy=strategy)


class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dim, strategy):
        y = _softmax(x, dim, strategy=strategy)
        ctx.save_for_backward(y)
        ctx.dim, ctx.input_dtype, ctx.strategy = dim, x.dtype, strategy
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        return _softmax_backward_data(grad, y, ctx.dim, ctx.input_dtype, strategy=ctx.strategy), None, None


def softmax(x, dim=-1, dtype=None, *, strategy='auto'):
    # dtype 转换属于接口准备，Softmax 本身始终进入自研内核。
    if dtype is not None:
        x = x.to(dtype=dtype)
    return _Softmax.apply(x, dim, strategy)
