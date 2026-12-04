# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""PPU native/direct/registered contract runs in separate processes."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def child(mode, seed):
    import torch
    from ops.scatter_ import scatter_triton, register_a1
    from ops.scatter_.test.cases import cases
    torch.manual_seed(seed)
    count = {'n': 0}
    if mode == 'registered':
        lib = register_a1('CUDA', count, platform='thead-ppu')
    fn = scatter_triton if mode == 'direct' else lambda d, dim, i, s: d.scatter_(dim, i, s)
    out = []
    with torch.no_grad():
        for name, d, dim, i, s in cases('cuda:0'):
            # Values vary with the seed; indices retain unique targets.
            if d.is_floating_point():
                d.add_(seed % 7)
                if isinstance(s, torch.Tensor):
                    s = s + seed % 5
            v = d._version
            ptr, strides, offset = d.data_ptr(), d.stride(), d.storage_offset()
            y = fn(d, dim, i, s)
            assert y is d and d._version == v + 1
            assert (ptr, strides, offset) == (d.data_ptr(), d.stride(), d.storage_offset())
            out.append([name, d.cpu().tolist(), list(strides)])
    for ctx in (torch.no_grad, torch.inference_mode):
        with ctx():
            d = torch.zeros(7, device='cuda')
            fn(d, 0, torch.tensor([1, 5], device='cuda'), 3.)
            assert d.tolist() == [0., 3., 0., 0., 0., 3., 0.]
    # reduce overloads deliberately retain native dispatch; validate no hit.
    if mode != 'direct':
        n = count['n']
        for reduction in ('add', 'multiply'):
            d = torch.ones(3, device='cuda')
            d.scatter_(0, torch.tensor([1], device='cuda'), 2., reduce=reduction)
            assert count['n'] == n
            out.append([reduction, d.tolist()])
    # Autograd support is not claimed for direct entry. Backend registration
    # must leave native autograd/in-place guards intact.
    if mode != 'direct':
        src = torch.arange(5., device='cuda', requires_grad=True)
        dst = torch.zeros(7, device='cuda')
        dst.scatter_(0, torch.tensor([0, 2, 3, 4, 6], device='cuda'), src)
        dst.sum().backward()
        assert torch.equal(src.grad, torch.ones_like(src))
        leaf = torch.ones(7, device='cuda', requires_grad=True)
        try:
            leaf.scatter_(0, torch.tensor([1], device='cuda'), 3.)
        except RuntimeError:
            pass
        else:
            raise AssertionError('leaf mutation accepted')
    if mode == 'registered':
        assert count['n'] > 0
    torch.cuda.synchronize()
    print('RESULT=' + json.dumps({'values': out, 'hits': count['n']}))


def main():
    folder = ROOT / 'ops/scatter_/reports/contracts'
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for seed in (17, 29, 43):
        runs = {}
        for mode in ('native', 'direct', 'registered'):
            p = subprocess.run([sys.executable, __file__, mode, str(seed)],
                               cwd=ROOT, capture_output=True, text=True, timeout=120)
            (folder / f'{seed}-{mode}.log').write_text(p.stdout + p.stderr)
            assert p.returncode == 0, (mode, p.stdout, p.stderr)
            runs[mode] = json.loads(next(x[7:] for x in p.stdout.splitlines() if x.startswith('RESULT=')))
        assert runs['native']['values'] == runs['registered']['values']
        assert runs['native']['values'][:-2] == runs['direct']['values']
        records[seed] = {mode: {'cases': len(r['values']), 'hits': r['hits']} for mode, r in runs.items()}
    (folder / 'summary.json').write_text(json.dumps(records, indent=2))
    print('PASS: three seeds, independent native/direct/registered processes')


if __name__ == '__main__':
    if len(sys.argv) == 3:
        child(sys.argv[1], int(sys.argv[2]))
    else:
        main()
