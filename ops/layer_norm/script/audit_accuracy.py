"""Independent FP32 mathematical audit; reports strict failures without relaxing them.

Both template metrics are reported. Default exit status uses the stricter absolute
criterion; scale-relative assessment must be selected explicitly and justified.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from ops.layer_norm.kernel.api import initialize_device, native_layer_norm, native_layer_norm_backward
from ops.layer_norm.reference import mathematical_reference
from ops.layer_norm.test.kernel_level import SHAPES

DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def metrics(actual, expected, dtype):
    actual, expected = actual.detach().cpu().float(), expected.detach().cpu().float()
    error = (actual-expected).abs()
    maximum = error.max().item()
    scale = expected.abs().max().item()
    absolute_limit = 1e-5 if dtype == torch.float32 else 1e-2
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    # Match the template's max|reference| normalization, not per-element relative error.
    relative = maximum / scale if scale else (0. if maximum == 0 else None)
    return {"max_abs": maximum, "reference_scale": scale, "scale_relative": relative,
            "absolute_limit": absolute_limit,
            "absolute_pass": finite and maximum <= absolute_limit,
            "scale_relative_pass": finite and relative is not None and relative <= 5e-2,
            "absolute_bad_elements": int((error > absolute_limit).sum()),
            "elements": error.numel(), "finite": finite}


def audit(shape, norm, dtype, seed, variant, affine, device):
    torch.manual_seed(seed)
    x = torch.randn(shape).to(dtype)
    if variant == "zeros": x.zero_()
    if variant == "constant": x.fill_(1.25)
    if variant == "large": x.mul_(100)
    if variant == "low_variance": x = (1+x.float()*1e-3).to(dtype)
    if variant == "noncontiguous": x = torch.stack((x,x),-1)[...,0]
    w = torch.randn(norm).to(dtype) if affine in ("both","weight") else None
    b = torch.randn(norm).to(dtype) if affine in ("both","bias") else None
    dy = torch.randn_like(x)
    cx = x.detach().requires_grad_()
    cw = w.detach().requires_grad_() if w is not None else None
    cb = b.detach().requires_grad_() if b is not None else None
    native = torch.ops.aten.native_layer_norm.default(cx,norm,cw,cb,1e-5)
    native[0].backward(dy)
    # Independent FP32 computational graph, only round each final tensor once.
    fx = x.float().detach().requires_grad_()
    fw = w.float().detach().requires_grad_() if w is not None else None
    fb = b.float().detach().requires_grad_() if b is not None else None
    mathematical = mathematical_reference(fx,norm,fw,fb,1e-5)
    mathematical[0].backward(dy.float())
    dx = x.to(device)
    dw = w.to(device) if w is not None else None
    db = b.to(device) if b is not None else None
    custom = native_layer_norm(dx,norm,dw,db,1e-5)
    gradients = native_layer_norm_backward(dy.to(device),dx,norm,custom[1],custom[2],dw,db)
    names = ("y","mean","rstd","dx","dw","db")
    actuals = (*custom,*gradients)
    cpu_refs = (*native,cx.grad,cw.grad if cw is not None else None,cb.grad if cb is not None else None)
    math_refs = (*mathematical,fx.grad,fw.grad if fw is not None else None,fb.grad if fb is not None else None)
    comparisons = {}
    for name, got, ref, math_ref in zip(names,actuals,cpu_refs,math_refs):
        if ref is not None:
            rounded_math = math_ref.detach().to(dtype)
            comparisons[name] = {"custom_vs_native_cpu": metrics(got,ref,dtype),
                                 "custom_vs_fp32_math": metrics(got,rounded_math,dtype),
                                 "native_cpu_vs_fp32_math": metrics(ref,rounded_math,dtype)}
    # Isolate backward arithmetic from rounding of saved mean/rstd.
    rows, n = x.numel()//int(torch.tensor(norm).prod()), int(torch.tensor(norm).prod())
    plain = x.float().reshape(rows,n)
    upstream = dy.float().reshape(rows,n)
    mean = custom[1].detach().cpu().float().reshape(rows,1)
    inv = custom[2].detach().cpu().float().reshape(rows,1)
    xhat = (plain-mean)*inv
    g = upstream*(w.float().reshape(1,n) if w is not None else 1.)
    saved_dx = (g-g.mean(1,keepdim=True)-xhat*(g*xhat).mean(1,keepdim=True))*inv
    saved_refs = (saved_dx.reshape(shape), (upstream*xhat).sum(0).reshape(norm), upstream.sum(0).reshape(norm))
    for name,got,ref in zip(("dx","dw","db"),gradients,saved_refs):
        if got is not None:
            comparisons[name]["custom_vs_saved_stats_formula"] = metrics(got,ref.to(dtype),dtype)
    return {"shape":shape,"normalized_shape":norm,"dtype":str(dtype),"seed":seed,
            "variant":variant,"affine":affine,"comparisons":comparisons}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='supa')
    parser.add_argument('--criterion',choices=('absolute','scale-relative'),default='absolute')
    args=parser.parse_args()
    initialize_device(args.device)
    cases=[(s,n,d,seed,'random','both') for (s,n),d,seed in itertools.product(SHAPES,DTYPES,(17,42,123))]
    cases += [((2,127),(127,),d,42,v,'both') for d,v in itertools.product(DTYPES,('zeros','constant','large','low_variance','noncontiguous'))]
    cases += [((2,127),(127,),d,42,'random',a) for d,a in itertools.product(DTYPES,('none','weight','bias'))]
    failures={'absolute':0,'scale-relative':0}
    tensor_failures={'absolute':0,'scale-relative':0}
    for case in cases:
        record=audit(*case,device=args.device)
        for criterion,key in (('absolute','absolute_pass'),('scale-relative','scale_relative_pass')):
            bad=sum(not c['custom_vs_fp32_math'][key] for c in record['comparisons'].values())
            failures[criterion] += bool(bad)
            tensor_failures[criterion] += bad
        print(json.dumps(record),flush=True)
    print(json.dumps({'audit':'fp32_math_cast_to_input_dtype','cases':len(cases),
                      'failed_cases':failures,'failed_tensor_comparisons':tensor_failures,
                      'exit_criterion':args.criterion,
                      'status':'FAIL' if failures[args.criterion] else 'PASS'}),flush=True)
    raise SystemExit(1 if failures[args.criterion] else 0)


if __name__=='__main__': main()
