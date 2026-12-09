"""Three-precision forward/backward tests against CPU native and math oracles."""
import argparse
import itertools
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.kernel.api import CALLS, initialize_device, softmax, _softmax, _softmax_backward_data
from ops.softmax.reference import math_forward, math_backward

# Fixed before the first MLU test; never changed to hide a failure.
TOL = {torch.float32: (1e-5, 1e-5), torch.float16: (1e-3, 1e-2), torch.bfloat16: (1e-2, 1e-2)}
DEVICE = 'mlu'
SHAPES = [((2, 1), -1), ((3, 7), 1), ((4, 127), -1), ((4, 768), 1),
          ((2, 1025), -1), ((2, 4096), 1), ((2, 5000), -1), ((1, 16385), -1),
          ((2, 3, 17), 0), ((2, 3, 17), 1), ((2, 3, 17), -1),
          ((2, 3, 5, 7), 2), ((7,), 0), ((), -1)]


def assert_same(actual, expected, dtype):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    a, b = actual.detach().cpu(), expected.detach().cpu()
    torch.testing.assert_close(a, b, atol=TOL[dtype][0], rtol=TOL[dtype][1], equal_nan=True)
    valid = torch.isfinite(a) & torch.isfinite(b)
    return (a[valid].float() - b[valid].float()).abs().max().item() if valid.any() else 0.


def check_case(shape, dim, dtype, seed, variant='random', strategy='auto'):
    torch.manual_seed(seed)
    x = torch.randn(shape).to(dtype)
    if variant == 'zeros': x.zero_()
    if variant == 'constant': x.fill_(1.25)
    if variant == 'large': x = (x.float() * 1000).to(dtype)
    if variant == 'low_variance': x = (1 + x.float() * 1e-3).to(dtype)
    if variant in ('nan', 'positive_inf', 'negative_inf', 'all_negative_inf', 'masked'):
        if variant == 'all_negative_inf': x.fill_(float('-inf'))
        elif variant == 'masked': x[..., ::3] = float('-inf')
        else: x.reshape(-1)[0] = {'nan': float('nan'), 'positive_inf': float('inf'), 'negative_inf': float('-inf')}[variant]
    if variant == 'noncontiguous':
        x = torch.stack([x, x], -1)[..., 0]
    source = x.clone()
    device_x = x.to(DEVICE)
    if variant == 'noncontiguous':
        # A transpose round-trip creates a real strided device view without
        # depending on vendor stack/concat support for the tested low dtype.
        device_x = device_x.transpose(0,1).contiguous().transpose(0,1)
        assert not device_x.is_contiguous()
    device_x.requires_grad_()
    native_x = x.detach().clone().requires_grad_()
    native_y = torch.softmax(native_x, dim)
    y = softmax(device_x, dim, strategy=strategy)
    errors = {'y_native': assert_same(y, native_y, dtype),
              'y_math': assert_same(y, math_forward(x, dim), dtype)}
    grad = torch.randn_like(x)
    if variant == 'noncontiguous':
        device_grad = grad.to(DEVICE).transpose(0,1).contiguous().transpose(0,1)
    else:
        device_grad = grad.to(DEVICE)
    before = CALLS['backward']
    y.backward(device_grad)
    native_y.backward(grad)
    assert CALLS['backward'] == before + 1
    errors['dx_native'] = assert_same(device_x.grad, native_x.grad, dtype)
    # Independent VJP using the actually returned low-precision probabilities.
    errors['dx_math_saved_output'] = assert_same(device_x.grad, math_backward(grad, y.detach().cpu(), dim, dtype), dtype)
    again = _softmax(device_x.detach(), dim, strategy=strategy)
    torch.testing.assert_close(y.detach().cpu(), again.cpu(), atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(device_x.detach().cpu(), source, atol=0, rtol=0, equal_nan=True)
    if x.numel() and torch.isfinite(x).all():
        sums = y.detach().cpu().float().sum(dim=dim)
        torch.testing.assert_close(sums, torch.ones_like(sums), atol=TOL[dtype][0]*2, rtol=TOL[dtype][1])
        assert (y.detach().cpu() >= 0).all()
    return {'status': 'PASS', 'shape': shape, 'dim': dim, 'dtype': str(dtype),
            'seed': seed, 'variant': variant, 'strategy': strategy, 'max_abs': errors}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device',default='mlu',choices=['mlu','cuda','supa'])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--output')
    args = p.parse_args()
    global DEVICE
    DEVICE = initialize_device(args.device)
    records = []
    shapes = SHAPES[:3] if args.smoke else SHAPES
    for (shape, dim), dtype, seed in itertools.product(shapes, TOL, [42] if args.smoke else [17, 42, 123]):
        row = check_case(shape, dim, dtype, seed)
        records.append(row)
        print(json.dumps(row), flush=True)
    if not args.smoke:
        variants = ('zeros', 'constant', 'large', 'low_variance', 'noncontiguous',
                    'nan', 'positive_inf', 'negative_inf', 'all_negative_inf', 'masked')
        for dtype, variant in itertools.product(TOL, variants):
            row = check_case((2, 127), -1, dtype, 42, variant)
            records.append(row)
            print(json.dumps(row), flush=True)
        for shape, dim in [((0, 127), -1), ((2, 0, 3), 1), ((2, 0, 3), 2), ((0,), 0)]:
            for dtype in TOL:
                row = check_case(shape, dim, dtype, 42)
                records.append(row)
                print(json.dumps(row), flush=True)
        for dtype in TOL:
            row = check_case((2, 127), -1, dtype, 42, strategy='stream')
            records.append(row)
            print(json.dumps(row), flush=True)
    summary = {'status': 'PASS', 'layer': 'kernel', 'device':DEVICE, 'cases': len(records), 'calls': dict(CALLS),
               'tolerances': {str(k): {'atol': a, 'rtol': r} for k, (a, r) in TOL.items()}}
    print(json.dumps(summary), flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps({'summary': summary, 'records': records}, indent=2))


if __name__ == '__main__': main()
