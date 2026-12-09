"""Minimal vendor-baseline failure reproduction; not a custom-kernel test."""
import torch
import torch_br  # noqa: F401

x = torch.randn(4, 127).to(device="supa", dtype=torch.float16)
w = torch.ones(127).to(device="supa", dtype=torch.float16)
b = torch.zeros(127).to(device="supa", dtype=torch.float16)
print("torch", torch.__version__, "torch_br", torch_br.__version__, flush=True)
print("native FP16 LayerNorm, shape (4, 127)", flush=True)
y, mean, rstd = torch.ops.aten.native_layer_norm(x, (127,), w, b, 1e-5)
torch.supa.synchronize()
print("Native FP16 succeeded on this environment", flush=True)
