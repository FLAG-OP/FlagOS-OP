"""Run the three validation layers, edge checks and CPU-generated golden data."""
import argparse
from pathlib import Path
import subprocess
import sys
from functools import partial


def _make_perf(profile,n,dtype,direction):
    import torch
    from ops.layer_norm.kernel.api import initialize_device,native_layer_norm,native_layer_norm_backward
    device=initialize_device(profile.torch_device)
    dtype=getattr(torch,dtype)
    torch.manual_seed(42)
    x=torch.randn(4,n).to(device=device,dtype=dtype)
    w=torch.randn(n).to(device=device,dtype=dtype)
    b=torch.randn(n).to(device=device,dtype=dtype)
    dy=torch.randn(4,n).to(device=device,dtype=dtype)
    if direction=='forward':
        return lambda:native_layer_norm(x,(n,),w,b,1e-5)
    _,mu,rs=native_layer_norm(x,(n,),w,b,1e-5)
    return lambda:native_layer_norm_backward(dy,x,(n,),mu,rs,w,b,(True,True,True))


def perf_cases(profile):
    from common.perf import PerfCase
    if profile.torch_device.split(':')[0] not in ('cuda','mlu','supa'):
        return []
    return [PerfCase(case_id=f'layer_norm.custom.{direction}.{dtype}.4x{n}',
                    group='ops-layer-norm',level='op',
                    make_fn=partial(_make_perf,n=n,dtype=dtype,direction=direction),
                    warmup=20,iters=50)
            for n in (127,768,5000) for dtype in ('float32','float16','bfloat16')
            for direction in ('forward','backward')]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cuda','mlu','supa'],default='cuda')
    parser.add_argument('--golden',default='results/layer_norm/golden')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    operator=Path('ops/layer_norm')
    commands=[['test/kernel_level.py','--device',args.device],
              ['test/op_level.py','--device',args.device],
              ['test/framework_level.py','--device',args.device],
              ['test/edge_level.py','--device',args.device],
              ['script/gen_golden.py','--output',args.golden],
              ['script/check_accuracy.py','--device',args.device,'--golden',args.golden]]
    if args.device == 'supa':
        commands.insert(3, ['test/framework_eval.py', '--device', args.device])
        commands.insert(0, ['test/compatibility_level.py', '--device', args.device])
    for script,*options in commands:
        subprocess.run([sys.executable,str(operator/script),*options],cwd=root,check=True,timeout=900)


if __name__=='__main__': main()
