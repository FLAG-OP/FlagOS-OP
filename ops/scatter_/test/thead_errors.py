# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""Each invalid PPU call is isolated in its own process; bounds never launch.

The CPU native oracle covers invalid metadata/bounds. Native out-of-bounds
device kernels are deliberately not launched on the shared accelerator.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
CASES = ('lower_bound', 'upper_bound', 'dim', 'index_dtype', 'src_dtype',
         'rank', 'shape', 'overlap', 'alias', 'complex', 'deterministic')


def one(kind):
    import torch
    from ops.scatter_ import scatter_triton
    dst = torch.ones((3, 5), device='cuda')
    index = torch.zeros((3, 5), device='cuda', dtype=torch.long)
    src = torch.full_like(dst, 2.)
    dim = 1
    if kind == 'lower_bound': index[0, 0] = -1
    if kind == 'upper_bound': index[0, 0] = 5
    if kind == 'dim': dim = 2
    if kind == 'index_dtype': index = index.float()
    if kind == 'src_dtype': src = src.double()
    if kind == 'rank': index = index.flatten()
    if kind == 'shape': index = torch.zeros((4, 5), device='cuda', dtype=torch.long)
    if kind == 'overlap': dst = dst[:1].expand(3, 5)
    if kind == 'alias': src = dst
    if kind == 'complex': dst, src = dst.to(torch.complex64), src.to(torch.complex64)
    if kind == 'deterministic': torch.use_deterministic_algorithms(True)
    before = dst.cpu().clone()
    if kind in CASES[:7]:
        try:
            dst.cpu().scatter_(dim, index.cpu(), src.cpu())
        except (RuntimeError, IndexError):
            pass
        else:
            raise AssertionError('CPU native oracle accepted invalid input')
    try:
        scatter_triton(dst, dim, index, src)
    except (RuntimeError, IndexError, NotImplementedError) as e:
        assert torch.equal(dst.cpu(), before), 'destination modified before rejection'
        print(json.dumps({'case': kind, 'status': 'pass', 'error': type(e).__name__, 'message': str(e)}))
    else:
        raise AssertionError('invalid or unsupported call accepted')
    torch.cuda.synchronize()


def main():
    folder = ROOT / 'ops/scatter_/reports/errors'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in CASES:
        p = subprocess.run([sys.executable, __file__, kind], cwd=ROOT,
                           text=True, capture_output=True, timeout=30)
        (folder / f'{kind}.log').write_text(p.stdout + p.stderr)
        assert p.returncode == 0, (kind, p.stdout, p.stderr)
        rows.append(json.loads(p.stdout.strip()))
    (folder / 'summary.json').write_text(json.dumps(rows, indent=2))
    print(f'{len(rows)} pass / 0 fail; each error isolated in a fresh PPU process')


if __name__ == '__main__':
    one(sys.argv[1]) if len(sys.argv) > 1 else main()
