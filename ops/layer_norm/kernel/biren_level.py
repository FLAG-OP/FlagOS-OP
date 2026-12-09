"""Biren SUPA device kernels with explicit FP32 staging and synchronization."""
import ctypes
import functools
import os
from pathlib import Path

import torch
from .triton_level import CALLS, _validate

# 这是 Python 与壁仞 SUPA 内核之间的桥梁；计算公式在 hardware_level/layer_norm.su。
# ctypes 用于从 Python 调用编译好的动态库，data_ptr() 提供设备内存地址。


@functools.lru_cache(None)
def _library():
    # 加载动态库并声明参数类型；缓存避免每次计算都重新加载。
    path = os.environ.get("BISHE_BIREN_LIBRARY", str(Path(__file__).parent / "hardware_level/libbishe_layernorm.so"))
    lib = ctypes.CDLL(path)
    pointer = ctypes.c_void_p
    lib.bishe_ln_forward.argtypes = [pointer]*6 + [ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.bishe_ln_backward.argtypes = [pointer]*8 + [ctypes.c_int, ctypes.c_int]
    lib.bishe_ln_forward.restype = lib.bishe_ln_backward.restype = ctypes.c_int
    return lib


def _fp32(t):
    # 壁仞特殊布局可能“看上去连续”，但不能按普通数组地址直接读取。
    # 先物化切片，再在设备上复制成 BUFFER_ANY；不把计算转交给 CPU。
    # detach 表示这段暂存不建立自动求导链，反向由我们的独立实现负责。
    # torch_br COLMAJOR/LINEAR_BIAS can report contiguous logical strides while
    # data_ptr exposes a different physical layout. copy_ into a fresh ordinary
    # allocation converts that layout on-device; clone/contiguous preserve it.
    out = torch.empty(tuple(t.shape), dtype=torch.float32, device=t.device)
    # Materialize strided views first: torch_br copy_ cannot directly transform
    # some sliced tensors whose physical rank differs from their logical rank.
    out.copy_(t.detach().contiguous())
    if out.br_layout != "BUFFER_ANY":
        raise RuntimeError(f"Expected plain SUPA storage, got {out.br_layout}")
    return out


def native_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    # 分配 FP32 暂存，调用 SUPA 前向，最后转回约定的输出精度。
    shape, n, m, _ = _validate(x, normalized_shape, weight, bias,
                             allow_empty_norm=True, allow_mixed=True)
    stats_shape = tuple(x.shape[:-len(shape)]) + (1,)*len(shape)
    # CPU ATen 的混合精度契约：低精度输入+FP32 参数，统计量保留 FP32。
    stat_dtype = next((p.dtype for p in (weight, bias) if p is not None), x.dtype)
    if n == 0:
        CALLS["forward"] += 1
        # Half fill 不受支持；只对 FP16 先填 FP32。BF16 保持直接填充，
        # 当前厂商格式转换不能可靠保留 FP32 NaN 到 BF16 的值。
        fill_dtype = torch.float32 if stat_dtype == torch.float16 else stat_dtype
        return (torch.empty_like(x), torch.zeros(stats_shape,device=x.device,dtype=torch.float32).to(stat_dtype),
                torch.full(stats_shape,float('nan'),device=x.device,dtype=fill_dtype).to(stat_dtype))
    with torch.supa.device(x.device):
        xf = _fp32(x)
        w = _fp32(weight) if weight is not None else torch.ones(n,device=x.device)
        b = _fp32(bias) if bias is not None else torch.zeros(n,device=x.device)
        y = torch.empty_like(xf)
        mean = torch.empty(stats_shape,device=x.device,dtype=torch.float32)
        rstd = torch.empty_like(mean)
        if m:
            # 先等 PyTorch 的准备工作完成；动态库内部也同步，保证结果就绪。
            torch.supa.synchronize()
            status = _library().bishe_ln_forward(*[t.data_ptr() for t in (xf,w,b,y,mean,rstd)],m,n,eps)
            if status:
                raise RuntimeError(f"SUPA LayerNorm forward failed: {status}")
    CALLS["forward"] += 1
    return y.to(x.dtype),mean.to(stat_dtype),rstd.to(stat_dtype)


def native_layer_norm_backward(grad_out,x,normalized_shape,mean,rstd,weight=None,bias=None,output_mask=(True,True,True)):
    # 反向同样整理数据布局；动态库计算 dx、dw、db，再按 mask 返回。
    shape,n,m,_ = _validate(x,normalized_shape,weight,bias,
                          allow_empty_norm=True,allow_mixed=True)
    if n == 0:
        CALLS["backward"] += 1
        return (torch.empty_like(x) if output_mask[0] else None,
                torch.zeros_like(weight) if output_mask[1] and weight is not None else None,
                torch.zeros_like(bias) if output_mask[2] and bias is not None else None)
    with torch.supa.device(x.device):
        xf,dy,mf,rf = [_fp32(t) for t in (x,grad_out,mean,rstd)]
        w = _fp32(weight) if weight is not None else torch.ones(n,device=x.device)
        dx=torch.empty_like(xf)
        dw=torch.zeros(shape,device=x.device,dtype=torch.float32)
        db=torch.zeros_like(dw)
        if m:
            torch.supa.synchronize()
            status=_library().bishe_ln_backward(*[t.data_ptr() for t in (dy,xf,w,mf,rf,dx,dw,db)],m,n)
            if status:
                raise RuntimeError(f"SUPA LayerNorm backward failed: {status}")
    CALLS["backward"] += 1
    return (dx.to(x.dtype) if output_mask[0] else None,
            dw.to(weight.dtype) if output_mask[1] and weight is not None else None,
            db.to(bias.dtype) if output_mask[2] and bias is not None else None)
