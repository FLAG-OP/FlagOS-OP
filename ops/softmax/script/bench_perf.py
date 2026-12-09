"""Separate-process custom/native/FlagGems comparisons, no hidden baseline reset."""
import argparse
import itertools
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.kernel.api import initialize_device,softmax,_softmax,_softmax_backward_data
from ops.softmax.reference import math_forward,math_backward
from ops.softmax.test.kernel_level import assert_same

CASES=[((4,127),-1),((4,768),-1),((32,1024),-1),((2,5000),-1),((2,3,17),1),((1,16385),-1)]
DEVICE='mlu'


def measure(fn):
    for _ in range(20):fn()
    getattr(torch,DEVICE.split(':')[0]).synchronize()
    samples=[]
    # Five synchronized batches, 50 measured executions in total.
    for _ in range(5):
        start=time.perf_counter()
        for _ in range(10):fn()
        getattr(torch,DEVICE.split(':')[0]).synchronize()
        samples.append((time.perf_counter()-start)*1e6/10)
    return {'mean_us':statistics.mean(samples),'min_batch_us':min(samples),
            'max_batch_us':max(samples),'batch_stdev_us':statistics.stdev(samples),
            'warmup':20,'samples':50,'batch_means_us':samples,
            'scope':'synchronized_host_wall_time_including_allocation_and_launch'}


def worker(impl):
    initialize_device(DEVICE);torch.manual_seed(42)
    gems=None;import_error=None
    if impl=='flaggems':
        try:import flag_gems as gems
        except Exception as e:import_error=str(e)
    for index,((shape,dim),dtype,direction) in enumerate(itertools.product(CASES,(torch.float32,torch.float16,torch.bfloat16),('forward','backward'))):
        # Isolated CPU generator: third-party autotuning cannot change case inputs.
        generator=torch.Generator().manual_seed(4200+index)
        cpu=torch.randn(shape,generator=generator).to(dtype)
        cpu_grad=torch.randn(shape,generator=generator).to(dtype)
        digest=hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()+cpu_grad.view(torch.uint8).numpy().tobytes()).hexdigest()
        meta={'impl':impl,'shape':shape,'dim':dim,'dtype':str(dtype),'direction':direction,'input_sha256':digest,'device':DEVICE}
        x=cpu.to(DEVICE);grad=cpu_grad.to(DEVICE)
        expected=math_forward(cpu,dim)
        try:
            if impl in ('custom','stream'):
                strategy='stream' if impl=='stream' else 'auto'
                y=_softmax(x,dim,strategy=strategy)
                fn=(lambda:_softmax(x,dim,strategy=strategy)) if direction=='forward' else (
                    lambda:_softmax_backward_data(grad,y,dim,dtype,strategy=strategy))
            elif impl=='native':
                y=torch.ops.aten._softmax(x,dim,False)
                fn=(lambda:torch.ops.aten._softmax(x,dim,False)) if direction=='forward' else (
                    lambda:torch.ops.aten._softmax_backward_data(grad,y,dim,dtype))
            else:
                if import_error:raise RuntimeError(import_error)
                if not hasattr(gems,'softmax'):raise RuntimeError('installed FlagGems exports no softmax')
                y=gems.softmax(x,dim,False)
                if direction=='forward':fn=lambda:gems.softmax(x,dim,False)
                else:
                    if not hasattr(gems,'softmax_backward'):raise RuntimeError('installed FlagGems exports no softmax_backward')
                    fn=lambda:gems.softmax_backward(grad,y,dim,dtype)
            assert_same(y,expected,dtype)
            ref_dx=math_backward(cpu_grad,y.detach().cpu(),dim,dtype)
            if direction=='backward':assert_same(fn(),ref_dx,dtype)
            row={**meta,'status':'MEASURED',**measure(fn)}
        except Exception as e:
            # Baseline unavailable is explicit; custom failure remains fatal.
            row={**meta,'status':'FAIL' if impl in ('custom','stream') or isinstance(e,AssertionError) else 'UNAVAILABLE',
                 'error_type':type(e).__name__,'error':str(e)}
        print(json.dumps(row),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',choices=['custom','stream','native','flaggems']);p.add_argument('--output');p.add_argument('--device',default='mlu',choices=['mlu','cuda','supa']);args=p.parse_args()
    global DEVICE
    DEVICE=args.device
    if args.worker:return worker(args.worker)
    rows=[];worker_failures=[];root=Path(__file__).resolve().parents[3]
    providers=('custom','stream','native','flaggems') if DEVICE=='mlu' else ('custom','native','flaggems')
    for impl in providers:
        result=subprocess.run([sys.executable,__file__,'--worker',impl,'--device',DEVICE],cwd=root,text=True,capture_output=True,timeout=1200)
        if args.output:
            Path(args.output).parent.mkdir(parents=True,exist_ok=True)
            Path(args.output+'.'+impl+'.log').write_text(result.stdout+'\nSTDERR\n'+result.stderr)
        records=[json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
        if result.returncode or len(records)!=36:
            failure={'impl':impl,'exit_code':result.returncode,'completed_records':len(records),
                     'expected_records':36,'error':result.stderr[-1500:]}
            worker_failures.append(failure)
        rows.extend(records)
    hashes={}
    for row in rows:
        key=(tuple(row['shape']),row['dim'],row['dtype'],row['direction'])
        if key in hashes:assert hashes[key]==row['input_sha256'],('provider input mismatch',key)
        hashes[key]=row['input_sha256']
    status='FAIL' if any(r['status']=='FAIL' for r in rows) or any(f['impl'] in ('custom','stream') for f in worker_failures) else ('BASELINE_GAPS' if worker_failures or any(r['status']=='UNAVAILABLE' for r in rows) else 'PASS')
    summary={'status':status,'device':DEVICE,
             'measured':sum(r['status']=='MEASURED' for r in rows),
             'unavailable':sum(r['status']=='UNAVAILABLE' for r in rows),
             'worker_failures':worker_failures,'expected_records':36*len(providers),'records':rows}
    if args.output:Path(args.output).write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='records'}),flush=True)
    if summary['status']=='FAIL':raise SystemExit(1)
    if summary['status']=='BASELINE_GAPS':raise SystemExit(2)


if __name__=='__main__':main()
