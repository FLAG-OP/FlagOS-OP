"""BF16 device packing vs CPU RNE: all high words and both sides of every tie."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.kernel.api import initialize_device
from ops.softmax.kernel.biren_level import _cast_result


def main():
    initialize_device('supa');records=[]
    high=torch.arange(65536,dtype=torch.int64)<<16
    for low in (0,0x7fff,0x8000,0x8001):
        source=(high+low).to(torch.int32).view(torch.float32)
        expected=source.to(torch.bfloat16)
        actual=_cast_result(source.to('supa'),torch.bfloat16).cpu()
        torch.testing.assert_close(actual,expected,atol=0,rtol=0,equal_nan=True)
        records.append({'low_word':low,'values':source.numel(),'nan':int(torch.isnan(expected).sum())})
    print(json.dumps({'status':'PASS','check':'biren_bf16_bit_packing',
                      'values_checked':sum(r['values'] for r in records),'records':records}),flush=True)


if __name__=='__main__':main()
