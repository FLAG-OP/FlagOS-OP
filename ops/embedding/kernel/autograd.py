"""Shared embedding autograd with backend-specific dense backward semantics."""
import torch


def forward(ctx, backend, weight, indices, padding_idx, scale_grad_by_freq, sparse):
    ctx.backend = backend
    ctx.save_for_backward(indices)
    ctx.num_weights = weight.shape[0]
    ctx.padding_idx = padding_idx
    ctx.scale_grad_by_freq = scale_grad_by_freq
    ctx.sparse = sparse
    return backend.embedding(weight, indices, padding_idx, scale_grad_by_freq, sparse)


class EmbeddingFunction(torch.autograd.Function):
    @staticmethod
    def backward(ctx, grad_output):
        indices, = ctx.saved_tensors
        grad_weight = ctx.backend.embedding_backward(
            grad_output, indices, ctx.num_weights, ctx.padding_idx,
            ctx.scale_grad_by_freq, ctx.sparse,
        )
        return grad_weight, None, None, None, None


def apply(backend, weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    """Use dense semantic backward while retaining the inference direct path."""
    if not torch.is_grad_enabled():
        return backend.embedding(weight, indices, padding_idx, scale_grad_by_freq, sparse)

    class Bound(EmbeddingFunction):
        @staticmethod
        def forward(ctx, weight, indices, padding_idx, scale_grad_by_freq, sparse):
            return forward(ctx, backend, weight, indices, padding_idx, scale_grad_by_freq, sparse)

    return Bound.apply(weight, indices, padding_idx, scale_grad_by_freq, sparse)
