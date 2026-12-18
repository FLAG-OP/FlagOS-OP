"""Bind a P800 GELU backend without replacing its native CUDA kernel."""
import torch


def gelu(backend):
    class Gelu(torch.autograd.Function):
        @staticmethod
        def forward(ctx, input, approximate):
            ctx.approximate = approximate
            ctx.save_for_backward(input)
            return backend.gelu(input, approximate)

        @staticmethod
        def backward(ctx, grad):
            (input,) = ctx.saved_tensors
            return backend.gelu_backward(grad, input, ctx.approximate), None

    def apply(input, approximate="none"):
        if torch.is_grad_enabled() and input.requires_grad:
            return Gelu.apply(input, approximate)
        return backend.gelu(input, approximate)

    return apply
