"""Independent stable mathematical reference; no softmax operator in formulas."""
import torch


def math_forward(x, dim=-1, dtype=None):
    target = dtype or x.dtype
    z = x.to(dtype=target).double()
    if z.numel() == 0:
        return z.to(target)
    # Double-precision CPU oracle isolates device/compiler and FP32 rounding.
    e = (z - z.amax(dim=dim, keepdim=True)).exp()
    return (e / e.sum(dim=dim, keepdim=True)).to(target)


def math_backward(grad, output, dim, input_dtype):
    y, g = output.double(), grad.double()
    return (y * (g - (y * g).sum(dim=dim, keepdim=True))).to(input_dtype)
