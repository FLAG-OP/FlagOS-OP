"""Cambricon kernels: masked tails avoid the XPU-specific padding copies."""
from collections import Counter
import math

import torch
import triton
import triton.language as tl
CALLS = Counter()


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

# 中文阅读顺序：先看 _forward，再看下面的 native_layer_norm 包装函数。
# M：有多少行（组）；N：每行真实元素数；BW：向上补齐的计算宽度。
# 大写 X/Y 等在内核中表示设备内存指针；小写 x 等是加载后的数值。
# @triton.jit 让编译器将函数编译为设备程序，不是普通 Python 的逐句执行。
# tl.constexpr 是编译期已知的参数，可以据此生成专用代码。


@triton.jit
def _forward(X,W,B,Y,MU,RS,N:tl.constexpr,EPS:tl.constexpr,
             BW:tl.constexpr,HAS_W:tl.constexpr,HAS_B:tl.constexpr):
    # 一个 Triton program 负责一行；program 不是“一个硬件线程”。
    row=tl.program_id(0)
    # c 是 [0, 1, ..., BW-1] 这一整组列编号，不是单个数字。
    c=tl.arange(0,BW)
    # row*N+c 是地址偏移。c<N 是掩码，越界位置不读取，数值按 0 处理。
    # 转成 FP32 后累加，降低低精度求和的误差。
    x=tl.load(X+row*N+c,c<N,0).to(tl.float32)
    # 第一次归约：整行求和 / 真实元素数。补齐位置不能计入分母。
    mu=tl.sum(x,0)/N
    # 超出 N 的位置仍设为 0，防止它们影响第二次归约。
    z=tl.where(c<N,x-mu,0.)
    # 第二次归约得到方差；rsqrt(v) = 1 / sqrt(v)，即标准差的倒数。
    rs=tl.rsqrt(tl.sum(z*z,0)/N+EPS)
    # 没有提供 weight/bias 时，默认缩放为 1、偏移为 0。
    w=tl.full((BW,),1.,tl.float32)
    b=tl.full((BW,),0.,tl.float32)
    if HAS_W: w=tl.load(W+c,c<N,0).to(tl.float32)
    if HAS_B: b=tl.load(B+c,c<N,0).to(tl.float32)
    # 将结果写回设备内存；只有前 N 列有效。均值、倒数每行各存一个。
    tl.store(Y+row*N+c,z*rs*w+b,c<N)
    tl.store(MU+row,mu)
    tl.store(RS+row,rs)


@triton.jit
def _dx(X,DY,W,MU,RS,DX,N:tl.constexpr,BW:tl.constexpr,HAS_W:tl.constexpr):
    # 反向的第一部分：求输入梯度。初学时可以先跳过本函数。
    row=tl.program_id(0)
    c=tl.arange(0,BW)
    x=tl.load(X+row*N+c,c<N,0).to(tl.float32)
    dy=tl.load(DY+row*N+c,c<N,0).to(tl.float32)
    w=tl.full((BW,),1.,tl.float32)
    if HAS_W: w=tl.load(W+c,c<N,0).to(tl.float32)
    rs=tl.load(RS+row).to(tl.float32)
    z=tl.where(c<N,(x-tl.load(MU+row).to(tl.float32))*rs,0.)
    g=dy*w
    # z 是归一化输入；此处使用 LayerNorm 的一阶导数公式。
    # 两个 tl.sum 分别汇总 g 和 g*z，不是在重复做一次前向。
    out=(g-tl.sum(g,0)/N-z*tl.sum(g*z,0)/N)*rs
    tl.store(DX+row*N+c,out,c<N)


@triton.jit
def _affine(X,DY,MU,RS,DW,DB,M:tl.constexpr,N:tl.constexpr):
    # 反向的第二部分：所有行共同贡献每一列的 weight/bias 梯度。
    # 一次处理 32 列，沿行方向以 128 行为一块累加，最后对行求和。
    c=tl.program_id(0)*32+tl.arange(0,32)
    r=tl.arange(0,128)
    aw=tl.full((128,32),0.,tl.float32)
    ab=tl.full((128,32),0.,tl.float32)
    for start in range(tl.cdiv(M,128)):
        rows=start*128+r
        # [:,None] 把行编号变成列向量；[None,:] 把列编号变成行向量。
        # 二者广播后形成 128×32 的位置表，mask 同时屏蔽行、列越界。
        mask=(rows[:,None]<M)&(c[None,:]<N)
        x=tl.load(X+rows[:,None]*N+c[None,:],mask,0).to(tl.float32)
        g=tl.load(DY+rows[:,None]*N+c[None,:],mask,0).to(tl.float32)
        mu=tl.load(MU+rows,rows<M,0).to(tl.float32)
        rs=tl.load(RS+rows,rows<M,0).to(tl.float32)
        aw+=g*(x-mu[:,None])*rs[:,None]
        ab+=g
    tl.store(DW+c,tl.sum(aw,0),c<N)
    tl.store(DB+c,tl.sum(ab,0),c<N)


def native_layer_norm(x,normalized_shape,weight=None,bias=None,eps=1e-5):
    # 以下是主机侧 Python：检查输入、分配设备内存、启动上面的内核。
    shape,n,m,bw=_validate(x,normalized_shape,weight,bias)
    stats=tuple(x.shape[:-len(shape)])+(1,)*len(shape)
    # 例：输入 (2,8,32)，归一化 (32,)，统计量形状就是 (2,8,1)。
    with torch.mlu.device(x.device):
        xp=x.contiguous()
        # empty 只是分配空间，没有算出结果；_forward 会填入这些空间。
        y=torch.empty(x.shape,device=x.device,dtype=x.dtype)
        mu=torch.empty(stats,device=x.device,dtype=x.dtype)
        rs=torch.empty_like(mu)
        if m:
            # [(m,)] 启动 m 个 program。可选指针占位不会在 HAS_W/B 为假时读取。
            # num_warps 是编译器的执行配置，不可直接理解为“四个计算单元”。
            _forward[(m,)](xp,weight.contiguous() if weight is not None else xp,
                bias.contiguous() if bias is not None else xp,y,mu,rs,n,eps,bw,
                weight is not None,bias is not None,num_warps=4)
    CALLS['forward']+=1
    return y,mu,rs


def native_layer_norm_backward(dy,x,shape,mean,rstd,weight=None,bias=None,output_mask=(True,True,True)):
    # 主机侧反向包装：准备空间，并按需求启动 dx、仿射梯度内核。
    shape,n,m,bw=_validate(x,shape,weight,bias)
    with torch.mlu.device(x.device):
        xp,g=x.contiguous(),dy.contiguous()
        mu,rs=mean.contiguous(),rstd.contiguous()
        dx=torch.empty(x.shape,device=x.device,dtype=x.dtype) if output_mask[0] else None
        dw=db=None
        if m and dx is not None:
            _dx[(m,)](xp,g,weight.contiguous() if weight is not None else xp,mu,rs,dx,n,bw,weight is not None,num_warps=4)
        if (output_mask[1] and weight is not None) or (output_mask[2] and bias is not None):
            dw=torch.zeros(shape,device=x.device,dtype=x.dtype) if not m else torch.empty(shape,device=x.device,dtype=x.dtype)
            db=torch.empty_like(dw) if m else torch.zeros_like(dw)
            if m: _affine[(triton.cdiv(n,32),)](xp,g,mu,rs,dw,db,m,n,num_warps=4)
    CALLS['backward']+=1
    return dx,dw if output_mask[1] and weight is not None else None,db if output_mask[2] and bias is not None else None
