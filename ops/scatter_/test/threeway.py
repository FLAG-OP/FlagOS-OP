# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""Exact native / project / installed FlagGems Tensor-source comparison."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    table = torch._C._dispatch_dump_table('aten::scatter_.src')
    import flag_gems
    from flag_gems.ops.scatter import scatter_ as gems
    from ops.scatter_ import scatter_triton
    assert torch._C._dispatch_dump_table('aten::scatter_.src') == table, 'baseline dispatcher changed'
    rows=[]
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for shape in ((7, 19), (7, 1031), (128, 4096)):
            for seed in (17, 29, 43):
                torch.manual_seed(seed)
                dst=torch.randn(shape, device='cuda', dtype=dtype)
                src=torch.randn_like(dst)
                index=torch.arange(shape[-1]-1,-1,-1,device='cuda').expand(shape)
                native=dst.clone().scatter_(1,index,src)
                custom=scatter_triton(dst.clone(),1,index,src)
                upstream=gems(dst.clone(),1,index,src)
                torch.testing.assert_close(custom,native,rtol=0,atol=0)
                torch.testing.assert_close(upstream,native,rtol=0,atol=0)
                rows.append({'dtype':str(dtype),'shape':shape,'seed':seed,'status':'pass'})
    torch.cuda.synchronize()
    out={'version':flag_gems.__version__, 'detected_vendor':flag_gems.vendor_name,
         'device':torch.cuda.get_device_name(0), 'cases':rows,
         'scalar_source':'not applicable: FlagGems 4.2 scatter_ requires Tensor src',
         'global_enable':False}
    (ROOT/'ops/scatter_/reports/threeway.json').write_text(json.dumps(out,indent=2))
    print(f'{len(rows)} exact three-way cases PASS; no global FlagGems registration')


if __name__=='__main__':
    main()
