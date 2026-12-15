"""CSR-only training implementation shared by source and wheel registration."""
import torch

from . import platform


class SparseMm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, csr, dense, backend):
        ctx.backend = backend
        ctx.save_for_backward(csr, dense)
        return platform.spmm(backend, csr, dense)

    @staticmethod
    def backward(ctx, grad_out):
        csr, dense = ctx.saved_tensors
        need_vals, need_dense, _ = ctx.needs_input_grad
        values, rhs = platform.spmm_backward(
            ctx.backend, csr, dense, grad_out.contiguous(),
            need_vals=need_vals, need_dense=need_dense,
        )
        grad_csr = None
        if need_vals and values is not None:
            grad_csr = torch.sparse_csr_tensor(
                csr.crow_indices(), csr.col_indices(), values, csr.shape,
                device=csr.device,
            )
        return grad_csr, rhs if need_dense else None, None


def apply(csr, dense, backend):
    if csr.dtype != dense.dtype:
        raise ValueError(
            f"spmm expects self and dense to have the same dtype, got "
            f"{csr.dtype} and {dense.dtype}")
    if torch.is_grad_enabled() and (csr.requires_grad or dense.requires_grad):
        return SparseMm.apply(csr, dense, backend)
    return platform.spmm(backend, csr, dense)
