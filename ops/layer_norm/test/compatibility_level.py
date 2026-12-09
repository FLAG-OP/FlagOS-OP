"""Differential interface audit; gaps remain explicit nonzero results."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from ops.layer_norm.kernel.api import CALLS, initialize_device, layer_norm, native_layer_norm
from ops.layer_norm.register import registered
from ops.layer_norm.reference import mathematical_reference
from ops.layer_norm.test.kernel_level import TOLERANCES


def check(device, dtype, shape, norm, affine, mixed=False, seed=42):
    torch.manual_seed(seed)
    x=torch.randn(shape).to(dtype).requires_grad_()
    pdtype=torch.float32 if mixed else dtype
    w=torch.randn(norm).to(pdtype).requires_grad_() if affine in ('both','weight') else None
    b=torch.randn(norm).to(pdtype).requires_grad_() if affine in ('both','bias') else None
    label={'dtype':str(dtype),'shape':shape,'normalized_shape':norm,'affine':affine,'mixed':mixed,'seed':seed}
    try:
        ref=torch.ops.aten.native_layer_norm.default(x,norm,w,b,1e-5)
    except Exception as error:
        return dict(label,status='REFERENCE_REJECTED',error=str(error))
    dy=torch.randn_like(x)
    backward_reference='native_cpu'
    native_backward_error=None
    try:
        ref[0].backward(dy)
        expected_gradients=[t.grad if t is not None else None for t in (x,w,b)]
    except Exception as error:
        # This CPU version accepts bias-only FP32 affine in forward, but its
        # native backward rejects the FP32 statistics. Keep that failure visible
        # and independently differentiate the FP32 mathematical graph instead.
        if not (mixed and w is None and b is not None):
            return dict(label,status='REFERENCE_BACKWARD_ERROR',error=str(error))
        native_backward_error=str(error)
        fx=x.detach().float().requires_grad_()
        fb=b.detach().float().requires_grad_()
        mathematical_reference(fx,norm,None,fb,1e-5)[0].backward(dy.float())
        expected_gradients=[fx.grad.to(x.dtype),None,fb.grad.to(b.dtype)]
        backward_reference='independent_fp32_math'
    # Keep actual vendor input preparation separate from custom operator errors.
    try:
        gx=x.detach().to(device).requires_grad_()
        gw=w.detach().to(device).requires_grad_() if w is not None else None
        gb=b.detach().to(device).requires_grad_() if b is not None else None
    except Exception as error:
        return dict(label,status='DEVICE_INPUT_ERROR',error=str(error))
    try:
        actual=native_layer_norm(gx,norm,gw,gb,1e-5)
        atol,rtol=TOLERANCES[dtype]
        for got,expected in zip(actual,ref):
            torch.testing.assert_close(got.cpu(),expected,atol=atol,rtol=rtol,equal_nan=True)
        output=layer_norm(gx,norm,gw,gb,1e-5)
        output.backward(dy.to(device))
        for got,expected in zip((gx,gw,gb),expected_gradients):
            if expected is not None:
                torch.testing.assert_close(got.grad.cpu(),expected,atol=atol,rtol=rtol,equal_nan=True)
        for tensor in (gx,gw,gb):
            if tensor is not None: tensor.grad=None
        before=CALLS.copy()
        with registered(torch._C._dispatch_key_for_device(torch.device(device).type)):
            aten_stats=torch.ops.aten.native_layer_norm.default(gx,norm,gw,gb,1e-5)
            aten_output=torch.layer_norm(gx,norm,gw,gb,1e-5)
            for got,expected in zip(aten_stats,ref):
                torch.testing.assert_close(got.cpu(),expected,atol=atol,rtol=rtol,equal_nan=True)
            torch.testing.assert_close(aten_output.cpu(),ref[0],atol=atol,rtol=rtol,equal_nan=True)
            aten_output.backward(dy.to(device))
        for got,expected in zip((gx,gw,gb),expected_gradients):
            if expected is not None:
                torch.testing.assert_close(got.grad.cpu(),expected,atol=atol,rtol=rtol,equal_nan=True)
        assert CALLS['forward']-before['forward']==2
        assert CALLS['backward']>before['backward']
        return dict(label,status='PASS',statistics_dtype=str(ref[1].dtype),aten_verified=True,
                    backward_reference=backward_reference,native_backward_error=native_backward_error)
    except Exception as error:
        return dict(label,status='CUSTOM_GAP',error=str(error),
                    reference_statistics=[{'shape':list(t.shape),'dtype':str(t.dtype),
                                           'values':t.detach().flatten().tolist()[:8]} for t in ref[1:]])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='supa')
    args=parser.parse_args()
    initialize_device(args.device)
    rows=[]
    for dtype in TOLERANCES:
        for shape,norm in [((0,127),(127,)),((2,0,32),(32,)),((2,1),(1,)),((1,),(1,))]:
            for affine in ('both','none','weight','bias'):
                r=check(args.device,dtype,shape,norm,affine)
                rows.append(r); print(json.dumps(r),flush=True)
        for shape,norm in [((2,0),(0,)),((2,3,0),(3,0))]:
            for affine in ('both','none','weight','bias'):
                r=check(args.device,dtype,shape,norm,affine)
                rows.append(r); print(json.dumps(r),flush=True)
        if dtype!=torch.float32:
            for affine in ('both','weight','bias'):
                for seed in (17,42,123):
                    r=check(args.device,dtype,(2,127),(127,),affine,mixed=True,seed=seed)
                    rows.append(r); print(json.dumps(r),flush=True)
    counts={s:sum(r['status']==s for r in rows) for s in {r['status'] for r in rows}}
    print(json.dumps({'audit':'interface_compatibility','cases':len(rows),'counts':counts}),flush=True)
    raise SystemExit(1 if any(r['status']!='PASS' for r in rows) else 0)


if __name__=='__main__': main()
