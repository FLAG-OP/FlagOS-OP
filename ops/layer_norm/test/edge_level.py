"""Epsilon, device-strided input, sensitivity and gradient-mask regression."""
import argparse
import itertools
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.layer_norm.kernel.api import initialize_device,native_layer_norm,native_layer_norm_backward
from ops.layer_norm.test.kernel_level import TOLERANCES


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda')
    device=initialize_device(p.parse_args().device)
    total=0
    for dtype,eps in itertools.product(TOLERANCES,(1e-12,1e-3,0.1)):
        torch.manual_seed(123)
        base=torch.randn(3,17,2).to(dtype)
        x=base[...,0]
        xd=base.to(device)[...,0]
        assert not xd.is_contiguous()
        w=torch.randn(17).to(dtype)
        b=torch.randn(17).to(dtype)
        wd,bd=w.to(device),b.to(device)
        expected=torch.native_layer_norm(x,(17,),w,b,eps)
        actual=native_layer_norm(xd,(17,),wd,bd,eps)
        atol,rtol=TOLERANCES[dtype]
        for a,e in zip(actual,expected):
            torch.testing.assert_close(a.cpu(),e,atol=atol,rtol=rtol)
        changed=x.clone(); changed[1,5]+=1
        changed_y=native_layer_norm(changed.to(device),(17,),wd,bd,eps)[0].cpu()
        assert not torch.equal(changed_y[1],actual[0].cpu()[1]),'Local perturbation not consumed'
        torch.testing.assert_close(changed_y[[0,2]],actual[0].cpu()[[0,2]],atol=0,rtol=0)
        dy=torch.randn_like(x)
        for mask in itertools.product((False,True),repeat=3):
            ref=torch.ops.aten.native_layer_norm_backward(dy,x,(17,),expected[1],expected[2],w,b,mask)
            got=native_layer_norm_backward(dy.to(device),xd,(17,),actual[1],actual[2],wd,bd,mask)
            for enabled,a,e in zip(mask,got,ref):
                if enabled: torch.testing.assert_close(a.cpu(),e,atol=atol,rtol=rtol)
                else: assert a is None
        total+=1
    # Compare rejection behavior, without depending on version-specific messages.
    for shape,weight_shape in [((18,),(18,)),((),(17,)),((17,),(16,))]:
        for impl,dev in [(torch.native_layer_norm,'cpu'),(native_layer_norm,device)]:
            try: impl(torch.ones(3,17,device=dev),shape,torch.ones(weight_shape,device=dev),None,1e-5)
            except (RuntimeError,ValueError): pass
            else: raise AssertionError('Invalid shape accepted')
    print(json.dumps({'status':'PASS','epsilon_dtype_cases':total,'gradient_masks_per_case':8,
                      'device_noncontiguous':True,'local_input_sensitivity':True,'invalid_cases':3}))


if __name__=='__main__': main()
