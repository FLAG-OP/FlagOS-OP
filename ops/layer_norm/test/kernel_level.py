"""CPU-vs-accelerator differential tests, including genuine custom backward."""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from ops.layer_norm.kernel.api import CALLS, layer_norm, native_layer_norm, initialize_device
from ops.layer_norm.reference import native_reference

# Fixed before device testing. Reduction gradients also report maximum error.
TOLERANCES = {torch.float32: (3e-4, 3e-4), torch.float16: (2e-2, 2e-2),
              torch.bfloat16: (8e-2, 8e-2)}
SHAPES = [((2, 127), (127,)), ((4, 256), (256,)), ((2, 3, 32), (3, 32)),
          ((2, 768), (768,)), ((1, 5000), (5000,)), ((2, 8, 32), (32,))]


def check_case(shape, normalized, dtype, seed, variant="random", affine="both", device="cuda"):
    torch.manual_seed(seed)
    x = torch.randn(shape).to(dtype)
    if variant == "zeros":
        x.zero_()
    elif variant == "constant":
        x.fill_(1.25)
    elif variant == "large":
        x.mul_(100)
    elif variant == "low_variance":
        x = (1 + x.float() * 1e-3).to(dtype)
    elif variant == "noncontiguous":
        x = torch.stack((x, x), dim=-1)[..., 0]
        assert not x.is_contiguous()
    x.requires_grad_()
    w = torch.randn(normalized).to(dtype).requires_grad_() if affine in ("both", "weight") else None
    b = torch.randn(normalized).to(dtype).requires_grad_() if affine in ("both", "bias") else None
    dx = x.detach().to(device).requires_grad_()
    dw = w.detach().to(device).requires_grad_() if w is not None else None
    db = b.detach().to(device).requires_grad_() if b is not None else None
    ref = native_reference(x, normalized, w, b)
    got = native_layer_norm(dx, normalized, dw, db)
    atol, rtol = TOLERANCES[dtype]
    errors = {}
    for name, actual, expected in zip(("y", "mean", "rstd"), got, ref):
        torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=rtol)
        errors[name] = (actual.cpu().float() - expected.float()).abs().max().item()
    y = layer_norm(dx, normalized, dw, db)
    gradient = torch.randn_like(x)
    ref[0].backward(gradient)
    before = CALLS["backward"]
    y.backward(gradient.to(device))
    assert CALLS["backward"] > before, "Custom backward was not called"
    for name, actual, expected in zip(("dx", "dw", "db"), (dx, dw, db), (x, w, b)):
        if expected is not None:
            torch.testing.assert_close(actual.grad.cpu(), expected.grad, atol=atol, rtol=rtol)
            errors[name] = (actual.grad.cpu().float() - expected.grad.float()).abs().max().item()
    repeat = native_layer_norm(dx, normalized, dw, db)[0]
    # Do comparisons on CPU; some vendor backends lack isclose/isfinite kernels.
    torch.testing.assert_close(repeat.cpu(), got[0].cpu(), atol=0, rtol=0)
    return {"shape": shape, "normalized_shape": normalized, "dtype": str(dtype),
            "seed": seed, "variant": variant, "affine": affine, "status": "PASS", "max_abs": errors}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    initialize_device(args.device)
    shapes = SHAPES[:1] if args.smoke else SHAPES
    seeds = [42] if args.smoke else [17, 42, 123]
    total = 0
    for (shape, normalized), dtype, seed in itertools.product(shapes, TOLERANCES, seeds):
        print(json.dumps(check_case(shape, normalized, dtype, seed, device=args.device)), flush=True)
        total += 1
    if not args.smoke:
        for dtype, variant in itertools.product(TOLERANCES, ("zeros", "constant", "large", "low_variance", "noncontiguous")):
            print(json.dumps(check_case((2, 127), (127,), dtype, 42, variant=variant, device=args.device)), flush=True)
            total += 1
        for dtype, affine in itertools.product(TOLERANCES, ("none", "weight", "bias")):
            print(json.dumps(check_case((2, 127), (127,), dtype, 42, affine=affine, device=args.device)), flush=True)
            total += 1
    print(json.dumps({"status": "PASS", "cases": total, "calls": dict(CALLS)}), flush=True)


if __name__ == "__main__":
    main()
