"""Vendor-only NaN conversion probe; no custom LayerNorm imports."""
import json
import torch
import torch_br  # noqa: F401

x=torch.full((2,1),float('nan'),device='supa',dtype=torch.float32)
converted=x.to(torch.bfloat16).cpu()
direct=torch.full((2,1),float('nan'),device='supa',dtype=torch.bfloat16).cpu()
print(json.dumps({'diagnostic':'vendor_fp32_nan_to_bf16',
                  'fp32_isnan':torch.isnan(x.cpu()).tolist(),
                  'converted_isnan':torch.isnan(converted).tolist(),
                  'converted_isinf':torch.isinf(converted).tolist(),
                  'direct_isnan':torch.isnan(direct).tolist()}),flush=True)
torch.testing.assert_close(converted,direct,atol=0,rtol=0,equal_nan=True)
