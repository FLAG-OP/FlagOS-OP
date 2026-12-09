"""Biren SUPA Softmax with explicit layout conversion and stream synchronization."""
import ctypes
import functools
import math
import os
from pathlib import Path
import torch
from .triton_level import CALLS,canonical_dim


@functools.lru_cache(None)
def _library():
    path=os.environ.get('BISHE_SOFTMAX_BIREN_LIBRARY',str(Path(__file__).parent/'hardware_level/libbishe_softmax.so'))
    lib=ctypes.CDLL(path);p=ctypes.c_void_p;i=ctypes.c_int
    lib.bishe_softmax_forward.argtypes=[p,p,i,i,i]
    lib.bishe_softmax_backward.argtypes=[p,p,p,i,i,i]
    lib.bishe_softmax_pack_bf16.argtypes=[p,p,ctypes.c_int64]
    lib.bishe_softmax_forward.restype=lib.bishe_softmax_backward.restype=i
    lib.bishe_softmax_pack_bf16.restype=i
    return lib


def _plain(t):
    # Fresh BUFFER_ANY storage is required even for logically contiguous COLMAJOR tensors.
    out=torch.empty(tuple(t.shape),device=t.device,dtype=torch.float32)
    out.copy_(t.detach().contiguous())
    if out.br_layout!='BUFFER_ANY':raise RuntimeError('SUPA requires BUFFER_ANY storage')
    return out


def _check(x,dim):
    if x.device.type!='supa' or x.dtype not in (torch.float32,torch.float16,torch.bfloat16):
        raise RuntimeError('Biren requires FP32/FP16/BF16 SUPA input')
    return canonical_dim(x,dim)


def _cast_result(t,dtype):
    if dtype==torch.bfloat16:
        # The tested vendor cast and BF16 where() both turn NaN into zero.
        # Pack IEEE BF16 bits on-device; no CPU math or host-side NaN repair.
        result=torch.empty(tuple(t.shape),device=t.device,dtype=dtype)
        if t.numel():
            torch.supa.synchronize()
            status=_library().bishe_softmax_pack_bf16(t.data_ptr(),result.data_ptr(),t.numel())
            if status:raise RuntimeError(f'SUPA BF16 packing error {status}')
        return result
    return t.to(dtype)


def forward(x,dim=-1,half_to_float=False,*,strategy='auto'):
    dim=_check(x,dim)
    if strategy not in ('auto','stream'):raise ValueError('invalid strategy')
    if half_to_float and x.dtype!=torch.float16:raise RuntimeError('half_to_float requires float16')
    dtype=torch.float32 if half_to_float else x.dtype
    with torch.supa.device(x.device):
        out=torch.empty(tuple(x.shape),device=x.device,dtype=torch.float32)
        if x.numel():
            xx=_plain(x);n=x.shape[dim] if x.ndim else 1;inner=math.prod(x.shape[dim+1:]) if x.ndim else 1
            torch.supa.synchronize()
            status=_library().bishe_softmax_forward(xx.data_ptr(),out.data_ptr(),x.numel()//n,n,inner)
            if status:raise RuntimeError(f'SUPA Softmax forward error {status}')
        out=_cast_result(out,dtype)
    CALLS['forward']+=1;CALLS['supa_forward']+=1
    return out


def backward(grad,output,dim,input_dtype,*,strategy='auto'):
    dim=_check(output,dim)
    if grad.shape!=output.shape or grad.device!=output.device or grad.dtype!=output.dtype:
        raise RuntimeError('grad/output shape, dtype, device mismatch')
    if input_dtype not in (torch.float32,torch.float16,torch.bfloat16):raise RuntimeError('unsupported input dtype')
    if input_dtype!=output.dtype and not (input_dtype==torch.float16 and output.dtype==torch.float32):
        raise RuntimeError('unsupported gradient dtype combination')
    with torch.supa.device(output.device):
        dx=torch.empty(tuple(output.shape),device=output.device,dtype=torch.float32)
        if output.numel():
            g,y=_plain(grad),_plain(output)
            n=output.shape[dim] if output.ndim else 1;inner=math.prod(output.shape[dim+1:]) if output.ndim else 1
            torch.supa.synchronize()
            status=_library().bishe_softmax_backward(g.data_ptr(),y.data_ptr(),dx.data_ptr(),output.numel()//n,n,inner)
            if status:raise RuntimeError(f'SUPA Softmax backward error {status}')
        dx=_cast_result(dx,input_dtype)
    CALLS['backward']+=1;CALLS['supa_backward']+=1
    return dx
