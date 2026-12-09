"""Portable wrapper/ATen overhead; these are synchronized host timings."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.kernel.api import initialize_device,_softmax,_softmax_backward_data
from ops.softmax.register import registered
from ops.softmax.script import bench_perf
from ops.softmax.test.kernel_level import assert_same


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',required=True,choices=['mlu','cuda','supa'])
    device=initialize_device(p.parse_args().device);bench_perf.DEVICE=device
    key=torch._C._dispatch_key_for_device(device);torch.manual_seed(42);records=[]
    for shape,dim in [((4,127),1),((4,768),1),((2,3,17),1),((2,5000),1)]:
        x=torch.randn(shape).to(device);g=torch.randn(shape).to(device);y=_softmax(x,dim)
        for direction in ('forward','backward'):
            direct=(lambda:_softmax(x,dim)) if direction=='forward' else (lambda:_softmax_backward_data(g,y,dim,x.dtype))
            dispatched=(lambda:torch.ops.aten._softmax(x,dim,False)) if direction=='forward' else (lambda:torch.ops.aten._softmax_backward_data(g,y,dim,x.dtype))
            row={'shape':shape,'dim':dim,'direction':direction,'custom_wrapper':bench_perf.measure(direct)}
            try:
                assert_same(dispatched(),direct(),x.dtype)
                row['native']=bench_perf.measure(dispatched)
            except (RuntimeError,AssertionError) as e:row['native_error']=str(e)
            with registered(key):
                assert_same(dispatched(),direct(),x.dtype)
                row['registered_aten']=bench_perf.measure(dispatched)
            row['dispatch_delta_us']=row['registered_aten']['mean_us']-row['custom_wrapper']['mean_us']
            records.append(row)
    print(json.dumps({'status':'MEASURED','device':device,'scope':'synchronized host wall time including allocation, copies and launch; not pure kernel duration','records':records}),flush=True)


if __name__=='__main__':main()
