# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""C1 buffer construction / token masking consumer, isolated baseline runs."""
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OPS = ('empty_strided', 'empty_like', 'detach', 'detach_', 'item',
       '_local_scalar_dense', 'result_type', 'scatter_')


def child(mode):
    import torch
    calls, libs = {}, []
    for op in OPS:
        importlib.import_module('ops.' + op)
    if mode == 'registered':
        for op in OPS:
            if op in ('detach_', 'result_type'):
                continue
            calls[op] = {'n': 0}
            libs.append(importlib.import_module('ops.' + op).register_a1(
                'CUDA', counter=calls[op], platform='thead-ppu'))

    direct_calls = {op: 0 for op in OPS}

    def call(op, *args, **kwargs):
        if mode == 'direct' or (mode == 'registered' and op in ('detach_', 'result_type')):
            direct_calls[op] += 1
            if op == 'scatter_':
                from ops.scatter_ import scatter_triton
                return scatter_triton(*args, **kwargs)
            fn = getattr(importlib.import_module(f'ops.{op}.kernel.torch_level'), op + '_torch')
            return fn(*args, **kwargs)
        fn = torch.result_type if op == 'result_type' else getattr(torch.ops.aten, op)
        return fn(*args, **kwargs)

    x = torch.arange(3 * 1031, device='cuda', dtype=torch.float32).reshape(3, 1031)
    buf = call('empty_strided', x.shape, x.stride(), dtype=x.dtype, device=x.device)
    buf.copy_(x)
    scratch = call('empty_like', buf)
    scratch.copy_(buf)
    frozen = call('detach', scratch)
    assert frozen is not scratch and frozen.data_ptr() == scratch.data_ptr()
    assert call('detach_', scratch) is scratch
    dtype = call('result_type', frozen, 0.5)
    tokens = torch.tensor([[0, 17, 1030], [2, 53, 999], [1, 7, 101]], device='cuda')
    mask = torch.zeros_like(frozen, dtype=torch.bool)
    assert call('scatter_', mask, 1, tokens, True) is mask
    probabilities = frozen.masked_fill(~mask, float('-inf')).softmax(-1)
    scalar = call('item', probabilities.sum())
    local_scalar = call('_local_scalar_dense', probabilities[0].sum())
    assert isinstance(scalar, float) and isinstance(local_scalar, float)
    result = {'output': probabilities.cpu().tolist(), 'dtype': str(dtype),
              'item': scalar, 'local_scalar': local_scalar}
    if mode == 'registered':
        assert all(c['n'] > 0 for c in calls.values()), calls
        assert direct_calls['detach_'] > 0 and direct_calls['result_type'] > 0
    if mode == 'direct':
        assert all(direct_calls.values())
    print('RESULT=' + json.dumps({'result': result, 'hits': calls, 'direct_calls': direct_calls}))


def main():
    folder = ROOT / 'reports/thead-foundation/consumer'
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in ('native', 'direct', 'registered'):
        p = subprocess.run([sys.executable, __file__, mode], cwd=ROOT,
                           capture_output=True, text=True, timeout=120)
        (folder / f'{mode}.log').write_text(p.stdout + p.stderr)
        assert p.returncode == 0, (mode, p.stdout, p.stderr)
        results[mode] = json.loads(next(s[7:] for s in p.stdout.splitlines() if s.startswith('RESULT=')))
    assert results['native']['result'] == results['direct']['result'] == results['registered']['result']
    (folder / 'results.json').write_text(json.dumps(results, indent=2))
    print('PASS C1: all eight operators consumed; six A1 counters > 0; detach_/result_type direct counters > 0')


if __name__ == '__main__':
    child(sys.argv[1]) if len(sys.argv) > 1 else main()
