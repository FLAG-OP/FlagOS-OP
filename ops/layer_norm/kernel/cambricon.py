"""Cambricon profile for the validated Triton kernels."""
import torch

PLATFORM = "cambricon"


def available():
    try:
        import torch_mlu
    except ImportError:
        return False
    return torch.mlu.is_available()


def layer_norm_stats(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    from .cambricon_triton import native_layer_norm

    return native_layer_norm(input, normalized_shape, weight, bias, eps)


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    return layer_norm_stats(input, normalized_shape, weight, bias, eps)[0]


def layer_norm_backward(grad, input, normalized_shape, mean, rstd,
                        weight, bias, output_mask):
    from .cambricon_triton import native_layer_norm_backward

    return native_layer_norm_backward(
        grad, input, normalized_shape, mean, rstd, weight, bias, output_mask
    )
