"""One command validates kernel, ATen, BERT, boundaries and immutable golden data."""
import argparse
from functools import partial
from pathlib import Path
import subprocess
import sys


def _make_perf(profile,n,dtype,direction):
    import torch
    from ops.softmax.kernel.api import initialize_device,_softmax,_softmax_backward_data
    initialize_device(profile.torch_device)
    torch.manual_seed(42)
    x=torch.randn(4,n).to(device=profile.torch_device,dtype=getattr(torch,dtype))
    if direction=='forward':return lambda:_softmax(x,-1)
    y=_softmax(x,-1);g=torch.randn(tuple(y.shape)).to(device=y.device,dtype=y.dtype)
    return lambda:_softmax_backward_data(g,y,-1,x.dtype)


def perf_cases(profile):
    from common.perf import PerfCase
    if profile.torch_device.split(':')[0] not in ('mlu','cuda','supa'):return []
    return [PerfCase(case_id=f'softmax.custom.{direction}.{dtype}.4x{n}',group='ops-softmax',level='op',
                     make_fn=partial(_make_perf,n=n,dtype=dtype,direction=direction),warmup=20,iters=50)
            for n in (127,768,5000) for dtype in ('float32','float16','bfloat16')
            for direction in ('forward','backward')]


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='mlu',choices=['mlu','cuda','supa'])
    p.add_argument('--golden',default='results/softmax/golden');p.add_argument('--output',default='results/softmax')
    args=p.parse_args();root=Path(__file__).resolve().parents[2];operator=root/'ops/softmax'
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    commands=[['test/kernel_level.py','--output',str(out/'kernel.json')],['test/op_level.py'],
              ['test/framework_level.py'],['test/edge_level.py']]
    if not (Path(args.golden)/'manifest.json').exists():commands.append(['script/gen_golden.py','--output',args.golden])
    commands.append(['script/check_accuracy.py','--golden',args.golden])
    for script,*options in commands:
        if script!='script/gen_golden.py':options += ['--device',args.device]
        subprocess.run([sys.executable,str(operator/script),*options],cwd=root,check=True,timeout=1200)
    print('SOFTMAX_ALL_VALIDATION_PASS',flush=True)


if __name__=='__main__':main()
