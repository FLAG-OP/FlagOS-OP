"""CPU-oracle ATen tests; vendor gaps reported independently."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.kernel.api import CALLS,initialize_device,softmax
from ops.softmax.register import registered
from ops.softmax.test.kernel_level import TOL,assert_same


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='mlu',choices=['mlu','cuda','supa'])
    device=initialize_device(p.parse_args().device);torch.manual_seed(42);records=[]
    key=torch._C._dispatch_key_for_device(device)
    cases=[(dtype,shape,dim,name,None) for dtype in TOL
           for shape,dim in [((4,127),-1),((2,3,17),1),((2,5000),-1)]
           for name in ('softmax.int','_softmax')]
    cases += [(dtype,(2,127),-1,'softmax.int',torch.float32)
              for dtype in (torch.float16,torch.bfloat16)]
    for dtype,shape,dim,name,output_dtype in cases:
        cpu=torch.randn(shape).to(dtype).requires_grad_()
        ref=torch.softmax(cpu,dim,dtype=output_dtype)
        grad=torch.randn(shape).to(ref.dtype);ref.backward(grad)
        x=cpu.detach().to(device).requires_grad_();g=grad.to(device)
        def invoke():
            return (torch.ops.aten.softmax.int(x,dim,dtype=output_dtype) if name=='softmax.int'
                    else torch.ops.aten._softmax(x,dim,False))
        native_status='AVAILABLE';native=None
        try:
            native=invoke();native.backward(g)
            assert_same(native,ref,ref.dtype);assert_same(x.grad,cpu.grad,dtype)
        except AssertionError as e:native_status='MISMATCH';native_error=str(e)
        except RuntimeError as e:native_status='UNSUPPORTED';native_error=str(e)
        x.grad=None;before=CALLS.copy()
        with registered(key):
            got=invoke();got.backward(g)
        assert CALLS['forward']>before['forward'] and CALLS['backward']>before['backward']
        errors={'y':assert_same(got,ref,ref.dtype),'dx':assert_same(x.grad,cpu.grad,dtype)}
        after=CALLS.copy()
        try:restored=invoke()
        except RuntimeError:assert native_status=='UNSUPPORTED'
        else:
            if native is not None:
                torch.testing.assert_close(restored.cpu(),native.detach().cpu(),atol=0,rtol=0,equal_nan=True)
        assert CALLS==after
        row={'interface':name,'shape':shape,'dim':dim,'dtype':str(dtype),'max_abs':errors,'native_status':native_status}
        if native_status!='AVAILABLE':row['native_error']=native_error
        records.append(row)
    x=torch.randn(2,127).to(device=device,dtype=torch.float16).requires_grad_()
    y=softmax(x,-1,dtype=torch.float32)
    (y*torch.randn(y.shape).to(device)).sum().backward()
    assert x.grad is not None and x.grad.dtype==x.dtype and y.dtype==torch.float32
    print(json.dumps({'status':'PASS','layer':'op','cases':len(records)+1,
        'vendor_baseline_gaps':sum(r['native_status']!='AVAILABLE' for r in records),
        'calls':dict(CALLS),'records':records}),flush=True)


if __name__=='__main__':main()
