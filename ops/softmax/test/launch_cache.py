"""Check cached launches against fresh JIT launches with changing pointer alignment/data."""
import argparse,os,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.softmax.kernel.api import initialize_device,_softmax,_softmax_backward_data
from ops.softmax.test.kernel_level import assert_same

def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='mlu');device=initialize_device(p.parse_args().device)
 torch.manual_seed(20261111);records=[]
 for dtype in (torch.float32,torch.float16,torch.bfloat16):
  for offset in (0,1,2,3):
   for repeat in range(2):
    cpu=torch.randn(4*127+offset).to(dtype);x=cpu.to(device)[offset:].reshape(4,127)
    g=torch.randn(4,127).to(dtype).to(device)
    os.environ['BISHE_SOFTMAX_JIT_CACHE']='1';y=_softmax(x,1);dy=_softmax_backward_data(g,y,1,dtype);ys=y.cpu().clone();ds=dy.cpu().clone()
    os.environ['BISHE_SOFTMAX_JIT_CACHE']='0';ref=_softmax(x,1);ref_dx=_softmax_backward_data(g,ref,1,dtype)
    assert_same(ys,torch.softmax(cpu[offset:].reshape(4,127),1),dtype)
    assert_same(ys,ref,dtype);assert_same(ds,ref_dx,dtype)
    records.append({'dtype':str(dtype),'offset':offset,'repeat':repeat,'status':'PASS'})
 os.environ.pop('BISHE_SOFTMAX_JIT_CACHE',None)
 print(json.dumps({'status':'PASS','cases':len(records),'records':records}),flush=True)
if __name__=='__main__':main()
