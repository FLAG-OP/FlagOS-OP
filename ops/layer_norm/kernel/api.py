"""Select the custom implementation by tensor device, never silently fallback."""
import torch
from . import triton_level
# 本文件是统一入口，不是芯片上的数学计算主体。
# CALLS 是调用计数器：测试用它确认确实走到了自研前向/反向。
CALLS = triton_level.CALLS


def initialize_device(device):
    # 导入厂商扩展后，PyTorch 才认识 mlu（寒武纪）或 supa（壁仞）设备。
    if device.startswith("mlu"):
        import torch_mlu  # noqa: F401
    elif device.startswith("supa"):
        import torch_br  # noqa: F401
    return device


def _backend(x):
    # 看输入张量 x 放在哪种设备上，再选择对应实现模块。
    if x.device.type == "mlu":
        from . import mlu_level
        return mlu_level
    if x.device.type == "supa":
        from . import biren_level
        return biren_level
    return triton_level


def native_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    # normalized_shape 指定要一起归一化的末尾维度，例如 (768,)。
    # 返回三个值：输出 y、均值 mean、标准差倒数 rstd。
    return _backend(x).native_layer_norm(x, normalized_shape, weight, bias, eps)


def native_layer_norm_backward(dy,x,shape,mean,rstd,weight=None,bias=None,output_mask=(True,True,True)):
    # dy 是后续计算传来的输出梯度，不是前向输出 y。
    # output_mask 决定是否需要 dx、dweight、dbias。
    return _backend(x).native_layer_norm_backward(dy,x,shape,mean,rstd,weight,bias,output_mask)


class _Autograd(torch.autograd.Function):
    # 告诉 PyTorch：这个操作前向怎么做，反向时要调用哪个自研函数。
    @staticmethod
    def forward(ctx,x,shape,weight,bias,eps):
        y,mean,rstd = native_layer_norm(x,shape,weight,bias,eps)
        # ctx 是本次调用的“记事本”，保存反向还要用的张量。
        ctx.save_for_backward(x,mean,rstd,weight,bias)
        ctx.shape=shape
        return y

    @staticmethod
    def backward(ctx,dy):
        x,mean,rstd,w,b=ctx.saved_tensors
        dx,dw,db=native_layer_norm_backward(dy,x,ctx.shape,mean,rstd,w,b,
            (ctx.needs_input_grad[0],ctx.needs_input_grad[2],ctx.needs_input_grad[3]))
        # 与 forward 的五个输入一一对应；shape 和 eps 不提供梯度。
        return dx,None,dw,db,None


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
    # 常用入口只返回 y；内部统计量由 ctx 保存，供以后反向使用。
    return _Autograd.apply(x,tuple(normalized_shape),weight,bias,eps)
