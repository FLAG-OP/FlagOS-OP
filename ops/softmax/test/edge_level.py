"""Invalid arguments, sensitivity, dtype promotion, special values and API contract."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.kernel.api import initialize_device, softmax, _softmax, _softmax_backward_data, CALLS
from ops.softmax.test.kernel_level import TOL, assert_same
from ops.softmax.register import registered


def error_type(fn):
    try: fn()
    except (RuntimeError,IndexError,TypeError,ValueError) as e:
        # CPU uses NotImplementedError (a RuntimeError subclass) for integers;
        # vendor wrappers often use RuntimeError for the same unsupported dtype.
        return 'RuntimeError' if isinstance(e,RuntimeError) else type(e).__name__
    return None


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='mlu',choices=['mlu','cuda','supa'])
    DEVICE=initialize_device(parser.parse_args().device)
    torch.manual_seed(42)
    records=[]
    for dtype in TOL:
        source=torch.randn(2,127).to(dtype)
        x=source.to(DEVICE)
        y=softmax(x,-1)
        changed=source.clone();changed[0,3]+=2;changed=changed.to(DEVICE)
        z=softmax(changed,-1)
        assert not torch.equal(y.cpu()[0],z.cpu()[0])
        torch.testing.assert_close(y.cpu()[1],z.cpu()[1],atol=0,rtol=0)
        records.append({'check':'local_perturbation','dtype':str(dtype)})
        for dim in (-3,2):
            expected_error=error_type(lambda:torch.softmax(x.cpu(),dim))
            native_error=error_type(lambda:torch.softmax(x,dim))
            custom_error=error_type(lambda:softmax(x,dim))
            assert expected_error==custom_error and custom_error is not None,(expected_error,custom_error)
            records.append({'check':'invalid_dim','dim':dim,'dtype':str(dtype),'error':custom_error,
                            'native_error':native_error,'vendor_matches_cpu':native_error==expected_error})
    # Explicit requested dtype includes integer -> float conversion, supported by aten.softmax.
    x=torch.tensor([[1,2,3],[3,2,1]],device=DEVICE,dtype=torch.int32)
    assert_same(softmax(x,-1,dtype=torch.float32),torch.softmax(x.cpu(),-1,dtype=torch.float32),torch.float32)
    records.append({'check':'integer_explicit_float_dtype'})
    native_error=error_type(lambda:torch.softmax(x.cpu(),-1))
    custom_error=error_type(lambda:softmax(x,-1))
    assert native_error==custom_error
    # Direct low-level half_to_float route, including its input gradient dtype.
    x=torch.randn(2,127).to(device=DEVICE,dtype=torch.float16).requires_grad_()
    g=torch.randn(2,127).to(DEVICE)
    try:
        native=torch.ops.aten._softmax(x,-1,True)
        native.backward(g); dx=x.grad.clone(); x.grad=None
    except RuntimeError as e:
        records.append({'check':'native_half_to_float','status':'UNSUPPORTED','reason':str(e)})
        cpu=x.detach().cpu().requires_grad_();native=torch.softmax(cpu,-1,dtype=torch.float32)
        native.backward(g.cpu());dx=cpu.grad
    x.grad=None
    before=CALLS.copy()
    with registered(torch._C._dispatch_key_for_device(DEVICE.split(':')[0])):
        actual=torch.ops.aten._softmax(x,-1,True)
        actual.backward(g)
    assert_same(actual,native,torch.float32);assert_same(x.grad,dx,torch.float16)
    assert CALLS['forward']>before['forward'] and CALLS['backward']>before['backward']
    records.append({'check':'custom_half_to_float','status':'PASS'})
    print(json.dumps({'status':'PASS','layer':'edge','records':records}),flush=True)


if __name__=='__main__':main()
