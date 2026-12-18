"""Bind a selected kernel to an ATen schema without registering another library."""
from importlib import import_module


def make(entry):
    op = entry["operator"]
    kernel = import_module(f".ops.{op}.kernel.{entry['backend']}", __package__)
    if op == "embedding":
        from .ops.embedding.kernel.autograd import apply

        def embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
            return apply(kernel, weight, indices, padding_idx, scale_grad_by_freq, sparse)
        return embedding
    if op == "linear":
        return getattr(kernel, "linear_p800_direct" if entry["backend"] == "p800_kunlunxin"
                       else "linear_ppu_direct")
    if op == "layer_norm":
        def layer_norm(input, normalized_shape, weight=None, bias=None,
                       eps=1e-5, cudnn_enable=True):
            fn = getattr(kernel, "layer_norm_p800_direct" if entry["backend"] == "p800_kunlunxin"
                         else "layer_norm_ppu_direct")
            return fn(input, normalized_shape, weight, bias, eps)
        return layer_norm
    if op == "native_layer_norm" and entry["schema"] == "native_layer_norm.out":
        return getattr(kernel, "native_layer_norm_p800_direct_out"
                       if entry["backend"] == "p800_kunlunxin" else "native_layer_norm_ppu_direct_out")
    if op == "native_layer_norm":
        return kernel.native_layer_norm_ppu
    if op == "matmul":
        return kernel.matmul_ppu_direct
    if op == "softmax":
        return getattr(kernel, "softmax_p800_direct" if entry["backend"] == "p800_kunlunxin"
                       else "softmax_ppu_direct")
    if op == "_softmax":
        if entry["schema"] == "_softmax.out":
            return getattr(kernel, "_softmax_p800_direct_out"
                           if entry["backend"] == "p800_kunlunxin" else "_softmax_ppu_direct_out")
        return kernel._softmax_ppu
    if op == "efficient_attention":
        return kernel.efficient_attention_forward
    if op == "sdpa":
        from .ops.sdpa.kernel.autograd import apply

        def sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                 is_causal=False, *, scale=None, enable_gqa=False):
            return apply(kernel.sdpa_triton, query, key, value, attn_mask,
                         dropout_p, is_causal, scale, enable_gqa)
        return sdpa
    if op == "sdpa_math":
        from .ops.sdpa_math.kernel.autograd import apply
        impl, symbol = {
            "torch_level": ("torch", "sdpa_math_torch"),
            "p800_fast_level": ("p800", "sdpa_math_p800_fast"),
            "triton_level": ("triton", "sdpa_math_triton"),
        }[entry["backend"]]
        fn = getattr(kernel, symbol)

        def sdpa_math(query, key, value, attn_mask=None, dropout_p=0.0,
                      is_causal=False, dropout_mask=None, *, scale=None, enable_gqa=False):
            return apply(fn, impl, query, key, value, attn_mask, dropout_p,
                         is_causal, dropout_mask, scale=scale, enable_gqa=enable_gqa)
        return sdpa_math
    if op == "gelu":
        if entry["backend"] == "p800_kunlunxin":
            if entry.get("registration") != "autograd":
                raise ValueError("P800 GELU requires autograd-only registration for native fallback")
            from .p800_autograd import gelu
            return gelu(kernel)
        # Private copy in this wheel. The same-key native fallback would recurse.
        kernel._BASE_KEY_REGISTERED = True
        return kernel.gelu_triton
    if op == "spmm":
        from .ops.spmm.kernel.autograd import apply

        def spmm(self, dense):
            return apply(self, dense, kernel)
        return spmm
    raise ValueError(f"Unsupported candidate adapter: {entry['schema']}")
