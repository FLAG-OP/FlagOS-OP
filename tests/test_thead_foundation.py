# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""Native/direct/A1 contract comparison, each in a fresh process.

Run: python3 -m pytest tests/test_thead_foundation.py -q
Requires a PPU exposed as cuda:0. No FlagGems enable or monkeypatch baseline.
"""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OPS = ('empty_strided', 'empty_like', 'detach', 'detach_', 'item',
       '_local_scalar_dense', 'result_type')


def child(op, mode):
    import torch
    sys.path.insert(0, str(ROOT))
    from common.thead import is_available
    assert is_available(), 'PPU required'
    # ATen's ScalarType schema is exposed as an integer by torch.ops; this
    # package's public result_type API returns torch.dtype like torch.result_type.
    native = torch.result_type if op == 'result_type' else getattr(torch.ops.aten, op)
    fn = native
    count = {'n': 0}
    if mode == 'direct':
        fn = getattr(importlib.import_module(f'ops.{op}.kernel.torch_level'),
                     op + '_torch')
    elif mode == 'registered':
        reg = importlib.import_module(f'ops.{op}.register')
        libs = reg.register_a1('CUDA', counter=count, platform='thead-ppu')
        assert libs is not None
    records = []

    def meta(t):
        return [list(t.shape), list(t.stride()), str(t.dtype), str(t.device),
                str(t.layout), t.requires_grad, t._is_view()]

    def check(label, call):
        try:
            result = call()
            records.append([label, 'ok', result])
        except (RuntimeError, ValueError, TypeError, IndexError) as e:
            records.append([label, 'error', type(e).__name__])

    dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32,
              torch.int64, torch.float16, torch.bfloat16, torch.float32,
              torch.float64, torch.complex64, torch.complex128)
    if op == 'empty_strided':
        for dt in dtypes:
            for size, stride in [((), ()), ((0, 5), (17, 2)), ((3, 5), (1, 3)),
                                 ((3, 7), (19, 2)), ((3, 5), (0, 1)),
                                 ((7, 4097), (4097, 1))]:
                check(str((dt, size, stride)), lambda: meta(fn(size, stride, dtype=dt, device='cuda:0')))
        for size, stride in [((-1, 2), (2, 1)), ((2,), ()), ((2,), (-1,))]:
            check(str((size, stride)), lambda: meta(fn(size, stride, device='cuda:0')))
        check('default dtype', lambda: meta(fn((3, 7), (1, 3), device='cuda:0')))
        check('pin_memory=False', lambda: meta(fn((3, 7), (1, 3), device='cuda:0', pin_memory=False)))
        check('pin_memory=True CUDA', lambda: meta(fn((3, 7), (1, 3), device='cuda:0', pin_memory=True)))
    elif op == 'empty_like':
        for dt in dtypes:
            base = torch.empty((3, 7), dtype=dt, device='cuda')
            views = [base, base.t(), base[:, ::2], base[:1].expand(5, 7),
                     base[:0], torch.empty((), dtype=dt, device='cuda'),
                     torch.empty((2, 3, 5, 7), dtype=dt, device='cuda', memory_format=torch.channels_last)]
            for i, x in enumerate(views):
                for mf in (torch.preserve_format, torch.contiguous_format):
                    def run():
                        y = fn(x, memory_format=mf)
                        assert not x.numel() or y.data_ptr() != x.data_ptr()
                        return meta(y)
                    check(str((dt, i, mf)), run)
                check(str((dt, i, 'override')), lambda: meta(fn(x, dtype=torch.float32, device='cuda:0')))
        check('bad channels_last', lambda: meta(fn(base, memory_format=torch.channels_last)))
        for shape, mf in [((2, 3, 5, 7), torch.channels_last),
                          ((2, 3, 4, 5, 7), torch.channels_last_3d)]:
            x = torch.empty(shape, device='cuda', requires_grad=True)
            check(str(mf), lambda: meta(fn(x, memory_format=mf, layout=torch.strided, pin_memory=False)))
            check(str((mf, 'CPU override')), lambda: meta(fn(x, device='cpu', memory_format=mf)))
            check(str((mf, 'preserve grad input')), lambda: meta(fn(x)))
    elif op in ('detach', 'detach_'):
        for context in (torch.enable_grad, torch.no_grad, torch.inference_mode):
            for view in (False, True):
                def run():
                    with context():
                        leaf = torch.arange(21., device='cuda').reshape(3, 7).requires_grad_()
                        x = leaf.t() if view else leaf * 2
                        before = x.clone()
                        y = fn(x)
                        assert (y is x) == (op == 'detach_')
                        assert not y.requires_grad and y.grad_fn is None
                        assert y.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
                        assert torch.equal(y, before)
                        version = None if torch.is_inference_mode_enabled() else x._version
                        with torch.no_grad():
                            y.add_(1)
                        assert torch.equal(x, before + 1)
                        if version is not None:
                            assert x._version == y._version == version + 1
                        return [meta(y), y is x]
                check(str((context.__name__, view)), run)
        def grad():
            x = torch.ones(3, device='cuda', requires_grad=True)
            y = x * 2
            z = fn(y)
            assert not z.requires_grad
            (x * 3).sum().backward()
            assert torch.equal(x.grad, torch.full_like(x, 3))
            return True
        check('autograd', grad)
        def forward_ad():
            with torch.autograd.forward_ad.dual_level():
                x = torch.ones(3, device='cuda')
                dual = torch.autograd.forward_ad.make_dual(x, x)
                y = fn(dual)
                return torch.autograd.forward_ad.unpack_dual(y).tangent is None
        check('forward_ad', forward_ad)
    elif op in ('item', '_local_scalar_dense'):
        for dt in dtypes:
            for shape in ((), (1,), (1, 1)):
                x = torch.full(shape, 1, device='cuda', dtype=dt)
                def run():
                    # Work on the current non-default stream must finish before
                    # a Python scalar is returned (the host observes the value).
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        z = x.clone()
                        z.fill_(0)
                        y = fn(z)
                    assert y == 0
                    return [type(y).__name__, str(y)]
                check(str((dt, shape)), run)
        for n in (0, 2):
            check(f'numel={n}', lambda: str(fn(torch.arange(n, device='cuda'))))
        x = torch.arange(9., device='cuda').as_strided((1,), (2,), 3)
        check('singleton-storage-offset', lambda: str(fn(x)))
    else:
        for da in dtypes:
            for db in dtypes:
                for shapes in [((), (2,)), ((2,), ()), ((), ())]:
                    a = torch.empty(shapes[0], dtype=da, device='cuda')
                    b = torch.empty(shapes[1], dtype=db, device='cuda')
                    check(str((da, db, shapes)), lambda: str(fn(a, b)))
            a = torch.empty((), dtype=da, device='cuda')
            for scalar in (True, 2, 1.5, 1j):
                check(str((da, scalar)), lambda: [str(fn(a, scalar)), str(fn(scalar, a))])
        check('scalar_scalar', lambda: str(fn(1, 2.5)))
    if mode == 'registered':
        assert count['n'] > 0, (op, count)
    torch.cuda.synchronize()
    print('CONTRACT_JSON=' + json.dumps({'records': records, 'calls': count['n']}))


def test_contracts():
    out_dir = ROOT / 'reports/thead-foundation/contracts'
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for op in OPS:
        modes = ['native', 'direct']
        if op not in ('detach_', 'result_type'):
            modes.append('registered')
        outputs = {}
        for mode in modes:
            p = subprocess.run([sys.executable, __file__, op, mode], cwd=ROOT,
                               capture_output=True, text=True, timeout=90)
            (out_dir / f'{op}-{mode}.log').write_text(p.stdout + p.stderr)
            assert p.returncode == 0, (op, mode, p.stdout, p.stderr)
            data = json.loads(next(s.removeprefix('CONTRACT_JSON=')
                                   for s in p.stdout.splitlines() if s.startswith('CONTRACT_JSON=')))
            outputs[mode] = data
        results[op] = outputs
        (out_dir / 'results.json').write_text(json.dumps(results, indent=2))
        for mode in modes[1:]:
            assert outputs[mode]['records'] == outputs['native']['records'], (op, mode)


if __name__ == '__main__':
    child(*sys.argv[1:])
