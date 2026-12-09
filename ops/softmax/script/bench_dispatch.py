"""Small-operator overhead: preallocated launch / wrapper / ATen / native."""
import json
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.kernel.api import initialize_device,_softmax,_softmax_backward_data
from ops.softmax.kernel.triton_level import _forward,_backward,launch_config
from ops.softmax.register import registered
from ops.softmax.script.bench_perf import measure
from ops.softmax.test.kernel_level import assert_same


def main():
    initialize_device();torch.manual_seed(42);records=[]
    for shape,dim in [((4,127),1),((4,768),1),((2,3,17),1),((2,5000),1)]:
        x=torch.randn(shape,device='mlu');g=torch.randn_like(x)
        n=shape[dim];inner=math.prod(shape[dim+1:]);block,stream=launch_config(n)
        y=_softmax(x,dim);out=torch.empty_like(y);dx=torch.empty_like(x)
        direct_dx=_softmax_backward_data(g,y,dim,x.dtype)
        with torch.mlu.device(x.device):
            raw_f=lambda:_forward[(x.numel()//n,)](x,out,n,inner,block,stream,num_warps=4)
            raw_b=lambda:_backward[(x.numel()//n,)](g,y,dx,n,inner,block,stream,num_warps=4)
            raw_f();raw_b()
            assert_same(out,y,x.dtype);assert_same(dx,direct_dx,x.dtype)
            for direction,raw,direct,native in [
                ('forward',raw_f,lambda:_softmax(x,dim),lambda:torch.ops.aten._softmax(x,dim,False)),
                ('backward',raw_b,lambda:_softmax_backward_data(g,y,dim,x.dtype),
                 lambda:torch.ops.aten._softmax_backward_data(g,y,dim,x.dtype))]:
                row={'shape':shape,'dim':dim,'direction':direction,
                     'preallocated_launch':measure(raw),'custom_wrapper':measure(direct),'native':measure(native)}
                with registered():
                    dispatched=(lambda:torch.ops.aten._softmax(x,dim,False)) if direction=='forward' else (
                        lambda:torch.ops.aten._softmax_backward_data(g,y,dim,x.dtype))
                    row['registered_aten']=measure(dispatched)
                row['dispatch_delta_us']=row['registered_aten']['mean_us']-row['custom_wrapper']['mean_us']
                row['wrapper_delta_us']=row['custom_wrapper']['mean_us']-row['preallocated_launch']['mean_us']
                records.append(row)
    print(json.dumps({'status':'MEASURED','scope':'host_wall_time; preallocated is launch-inclusive, not device-only kernel duration',
                      'cases':len(records),'records':records}),flush=True)


if __name__=='__main__':main()
