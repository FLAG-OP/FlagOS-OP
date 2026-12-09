"""P800: physically padded, unmasked block reductions for the tested XMLIR stack.

The row-streaming organization follows the repository's Softmax teaching example.
Uses -inf padding, arbitrary-axis materialization and independent custom backward.
"""
import math
import os
import torch
import triton
import triton.language as tl
from .triton_level import CALLS,canonical_dim


@triton.jit
def _forward(X,Y,WIDTH:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);c=tl.arange(0,BLOCK)
    maximum=float('-inf')
    for start in range(tl.cdiv(WIDTH,BLOCK)):
        x=tl.load(X+row*WIDTH+start*BLOCK+c).to(tl.float32)
        maximum=tl.maximum(maximum,tl.max(x,0))
    denominator=0.
    for start in range(tl.cdiv(WIDTH,BLOCK)):
        x=tl.load(X+row*WIDTH+start*BLOCK+c).to(tl.float32)
        denominator+=tl.sum(tl.exp(x-maximum),0)
    for start in range(tl.cdiv(WIDTH,BLOCK)):
        x=tl.load(X+row*WIDTH+start*BLOCK+c).to(tl.float32)
        tl.store(Y+row*WIDTH+start*BLOCK+c,tl.exp(x-maximum)/denominator)


@triton.jit
def _backward(G,Y,DX,WIDTH:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);c=tl.arange(0,BLOCK);dot=0.
    for start in range(tl.cdiv(WIDTH,BLOCK)):
        offset=row*WIDTH+start*BLOCK+c
        y=tl.load(Y+offset).to(tl.float32);g=tl.load(G+offset).to(tl.float32)
        dot+=tl.sum(y*g,0)
    for start in range(tl.cdiv(WIDTH,BLOCK)):
        offset=row*WIDTH+start*BLOCK+c
        y=tl.load(Y+offset).to(tl.float32);g=tl.load(G+offset).to(tl.float32)
        tl.store(DX+offset,y*(g-dot))


def _validate(x,dim):
    if x.device.type!='cuda' or x.dtype not in (torch.float32,torch.float16,torch.bfloat16):
        raise RuntimeError('P800 requires cuda-compatible FP32/FP16/BF16 input')
    return canonical_dim(x,dim)


def _device_context(device):
    if os.environ.get("BISHE_CUDA_BACKEND") == "ppu":
        return torch.cuda.device(device)
    from flag_gems.runtime import torch_device_fn
    return torch_device_fn.device(device)


def _arrange(x,dim):
    return x.reshape(1,1) if x.ndim==0 else x.movedim(dim,-1).contiguous()


def _restore(y,shape,dim):
    return y.reshape(()) if not shape else y.reshape(shape).movedim(-1,dim).contiguous()


def forward(x,dim=-1,half_to_float=False,*,strategy='auto'):
    dim=_validate(x,dim)
    if strategy not in ('auto','stream'):raise ValueError('invalid strategy')
    if half_to_float and x.dtype!=torch.float16:raise RuntimeError('half_to_float requires float16')
    dtype=torch.float32 if half_to_float else x.dtype
    if not x.numel():
        CALLS['forward']+=1
        return torch.empty(x.shape,device=x.device,dtype=dtype)
    with _device_context(x.device):
        ordered=_arrange(x,dim);n=ordered.shape[-1];m=x.numel()//n
        width=triton.cdiv(n,1024)*1024
        padded=torch.full((m,width),float('-inf'),device=x.device,dtype=x.dtype)
        padded[:,:n].copy_(ordered.reshape(m,n))
        out=torch.empty((m,width),device=x.device,dtype=dtype)
        _forward[(m,)](padded,out,width,1024,num_warps=4)
        result=out[:,:n].reshape(()) if x.ndim==0 else _restore(out[:,:n].contiguous(),ordered.shape,dim)
    CALLS['forward']+=1;CALLS['xpu_forward']+=1
    return result


def backward(grad,output,dim,input_dtype,*,strategy='auto'):
    dim=_validate(output,dim)
    if grad.shape!=output.shape or grad.dtype!=output.dtype or grad.device!=output.device:
        raise RuntimeError('grad/output shape, dtype, device mismatch')
    if input_dtype not in (torch.float32,torch.float16,torch.bfloat16):raise RuntimeError('unsupported input dtype')
    if input_dtype!=output.dtype and not (input_dtype==torch.float16 and output.dtype==torch.float32):
        raise RuntimeError('unsupported gradient dtype combination')
    if not output.numel():
        CALLS['backward']+=1
        return torch.empty(output.shape,device=output.device,dtype=input_dtype)
    with _device_context(output.device):
        yy,gg=_arrange(output,dim),_arrange(grad,dim)
        n=yy.shape[-1];m=output.numel()//n;width=triton.cdiv(n,1024)*1024
        y=torch.zeros((m,width),device=output.device,dtype=output.dtype);g=torch.zeros_like(y)
        y[:,:n].copy_(yy.reshape(m,n));g[:,:n].copy_(gg.reshape(m,n))
        # The tested XPU vectorizer rejects FP32 inputs with a direct FP16 store.
        # Keep matching kernel pointer dtypes; cast the finished gradient on-device.
        dx=torch.empty((m,width),device=output.device,dtype=output.dtype)
        _backward[(m,)](g,y,dx,width,1024,num_warps=4)
        result=(dx[:,:n].reshape(()) if output.ndim==0 else _restore(dx[:,:n].contiguous(),yy.shape,dim)).to(input_dtype)
    CALLS['backward']+=1;CALLS['xpu_backward']+=1
    return result
