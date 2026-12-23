"""Cambricon profile for the validated Triton kernels."""
import torch

PLATFORM = "cambricon"


def available():
    try:
        import torch_mlu
    except ImportError:
        return False
    return torch.mlu.is_available()


def softmax(input, dim, dtype=None):
    from .cambricon_triton import forward

    if dtype is not None:
        input = input.to(dtype=dtype)
    return forward(input, dim)


def softmax_backward(grad, output, dim, input_dtype):
    from .cambricon_triton import backward

    return backward(grad, output, dim, input_dtype)
