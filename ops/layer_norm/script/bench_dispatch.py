"""Paired direct-wrapper and A1 dispatch latency, 20 warmups/50 samples."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from ops.layer_norm.kernel.api import initialize_device,native_layer_norm
from ops.layer_norm.register import registered


def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda')
    device=initialize_device(p.parse_args().device)
    sync=getattr(torch,torch.device(device).type).synchronize
    x=torch.randn(4,127).to(device); w=torch.ones(127).to(device); b=torch.zeros(127).to(device)
    def bench(fn):
        for _ in range(20): fn()
        sync(); t=time.perf_counter()
        for _ in range(50): fn()
        sync(); return (time.perf_counter()-t)*1e6/50
    native=bench(lambda:torch.ops.aten.native_layer_norm(x,(127,),w,b,1e-5))
    direct=bench(lambda:native_layer_norm(x,(127,),w,b,1e-5))
    with registered(torch._C._dispatch_key_for_device(x.device.type)):
        dispatched=bench(lambda:torch.ops.aten.native_layer_norm(x,(127,),w,b,1e-5))
    print(json.dumps({'device':device,'shape':[4,127],'dtype':'float32','warmup':20,'iters':50,
                     'native_us':native,'custom_direct_us':direct,'custom_a1_us':dispatched,
                     'dispatch_delta_us':dispatched-direct,
                     'note':'End-to-end host wall time; allocation and launch included; small differences may be timing noise.'}))


if __name__=='__main__': main()
