"""Hash-checked, immutable mathematical golden regression."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.kernel.api import initialize_device,softmax
from ops.softmax.test.kernel_level import assert_same


def main():
    p=argparse.ArgumentParser();p.add_argument('--golden',required=True);p.add_argument('--device',default='mlu',choices=['mlu','cuda','supa']);args=p.parse_args()
    root=Path(args.golden);manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['reference']=='cpu_float64_stable_formula_with_output_dtype_rounding'
    device=initialize_device(args.device);records=[]
    for r in manifest['records']:
        path=root/r['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        case=torch.load(path,weights_only=True,map_location='cpu')
        x=case['x'].to(device).requires_grad_(); y=softmax(x,case['dim'])
        yf=assert_same(y,case['y'],x.dtype)
        y.backward(case['grad'].to(device));dx=assert_same(x.grad,case['dx'],x.dtype)
        records.append({'file':r['file'],'y_max_abs':yf,'dx_max_abs':dx})
    assert len(records)==manifest['cases']
    print(json.dumps({'status':'PASS','layer':'golden','cases':len(records),'records':records}),flush=True)


if __name__=='__main__':main()
