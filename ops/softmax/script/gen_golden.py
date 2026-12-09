"""Persist independently computed CPU mathematical inputs/outputs and hashes."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.reference import math_forward, math_backward


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists():
        raise FileExistsError('Golden dataset already exists; reuse it, do not overwrite reference results')
    records=[]
    for (shape,dim),dtype,seed in itertools.product(
        [((2,127),-1),((4,768),1),((2,5000),-1),((2,3,17),1),((1,16385),-1),((2,1),-1)],
        (torch.float32,torch.float16,torch.bfloat16),(17,42,123)):
        torch.manual_seed(seed)
        x=torch.randn(shape).to(dtype);g=torch.randn_like(x)
        y=math_forward(x,dim);dx=math_backward(g,y,dim,dtype)
        filename=f'{len(records):03d}.pt'
        torch.save({'x':x,'grad':g,'y':y,'dx':dx,'dim':dim},root/filename)
        records.append({'file':filename,'shape':shape,'dim':dim,'dtype':str(dtype),'seed':seed,
                        'sha256':hashlib.sha256((root/filename).read_bytes()).hexdigest()})
    manifest={'reference':'cpu_float64_stable_formula_with_output_dtype_rounding',
              'backward_reference':'float64_formula_using_saved_output_rounded_to_target_dtype',
              'cases':len(records),'records':records}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'status':'PASS','golden_generated':len(records)}),flush=True)


if __name__=='__main__':main()
