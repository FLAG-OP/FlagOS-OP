"""CPU oracle: preserve ATen output/statistics dtype and autograd semantics."""
import torch


def native_reference(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    if x.device.type != "cpu":
        raise ValueError("Golden reference must run on CPU")
    return torch.ops.aten.native_layer_norm.default(x, normalized_shape, weight, bias, eps)


def mathematical_reference(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    dims = tuple(range(x.ndim - len(normalized_shape), x.ndim))
    work = x.float()
    mean = work.mean(dims, keepdim=True)
    variance = ((work - mean) ** 2).mean(dims, keepdim=True)
    rstd = torch.rsqrt(variance + eps)
    y = (work - mean) * rstd
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype), mean, rstd
