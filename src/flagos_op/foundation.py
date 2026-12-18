"""Factories for reviewed foundation compositions, owned by the host registrar.

These factories use the existing torch-level compositions. Triton copies do not
provide an autograd formula and must not replace an Autograd dispatch key.
"""
from importlib import import_module


EXCLUSIONS = {
    "detach_": "C0 only; calling detach_ from its own replacement recurses",
    "empty": "C0 only; empty and empty_strided compositions form a cycle",
    "result_type": "C0 only; calls the same result_type entry again",
    "copy_": "torch composition recurses; Triton replacement lacks in-place autograd semantics",
    "dropout": "torch composition recurses; Triton replacement lacks a saved dropout mask for backward",
}

_SYMBOLS = {
    "type_as": "type_as_torch", "clone": "clone_torch",
    "contiguous": "contiguous_torch", "detach": "detach_torch",
    "empty_like": "empty_like_torch", "empty_strided": "empty_strided_torch", "item": "item_torch",
    "_local_scalar_dense": "_local_scalar_dense_torch",
}


def make(entry):
    """Return a callable without allocating or registering a Library.

    Keep native empty and copy_ registrations in the same process.
    The scalar factories target accelerator keys only because their CPU scalar
    extraction deliberately uses native CPU item.
    """
    op = entry["operator"]
    if op in EXCLUSIONS:
        raise ValueError(f"Unsafe foundation candidate {op}: {EXCLUSIONS[op]}")
    if op not in _SYMBOLS or entry.get("backend") != "torch_level":
        raise ValueError(f"Unsupported foundation candidate: {op}/{entry.get('backend')}")
    if entry.get("schema", op) != op:
        raise ValueError(f"Unsupported foundation schema: {entry.get('schema')}")
    kernel = import_module(f".ops.{op}.kernel.torch_level", __package__)
    fn = getattr(kernel, _SYMBOLS[op])
    if op == "empty_strided":
        def empty_strided(size, stride, *, dtype=None, layout=None, device=None,
                          pin_memory=None):
            import torch
            if len(size) != len(stride):
                raise RuntimeError("size and stride must have the same length")
            if any(s < 0 for s in size) or any(s < 0 for s in stride):
                raise RuntimeError("negative sizes or strides are unsupported")
            if layout not in (None, torch.strided):
                raise RuntimeError("empty_strided requires strided layout")
            result = fn(size, stride, dtype=dtype, layout=layout, device=device,
                        pin_memory=pin_memory)
            return result.as_strided(size, stride) if any(s == 0 for s in size) else result
        return empty_strided
    return fn
