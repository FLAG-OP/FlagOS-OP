"""Each implementation/direction/dtype/shape executes in its own process."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def worker(args):
    import torch
    from ops.layer_norm.kernel.api import native_layer_norm, native_layer_norm_backward, initialize_device
    initialize_device(args.device)
    device_api = getattr(torch, torch.device(args.device).type)
    torch.manual_seed(42)
    dtype = getattr(torch, args.dtype)
    x = torch.randn(4, args.n).to(device=args.device, dtype=dtype)
    weight = torch.randn(args.n).to(device=args.device, dtype=dtype)
    # Keep workload generation independent of vendor low-precision RNG support.
    bias = torch.randn(args.n).to(device=args.device, dtype=dtype)
    dy = torch.randn(4, args.n).to(device=args.device, dtype=dtype)
    if args.impl == "custom":
        forward = native_layer_norm
        backward = native_layer_norm_backward
    elif args.impl == "native":
        forward = torch.ops.aten.native_layer_norm.default
        backward = torch.ops.aten.native_layer_norm_backward.default
    else:
        try:
            import flag_gems
        except ImportError as error:
            print(json.dumps({"status": "UNAVAILABLE", "impl": args.impl,
                              "direction": args.direction, "reason": str(error)}))
            return
        forward = flag_gems.layer_norm
        backward = getattr(flag_gems, "native_layer_norm_backward", None)
        if args.direction == "backward" and backward is None:
            print(json.dumps({"status": "UNAVAILABLE", "impl": args.impl, "direction": args.direction,
                              "reason": "No native_layer_norm_backward export"}))
            return
    if args.direction == "forward":
        fn = lambda: forward(x, (args.n,), weight, bias, 1e-5)
    else:
        _, mean, rstd = forward(x, (args.n,), weight, bias, 1e-5)
        fn = lambda: backward(dy, x, (args.n,), mean, rstd, weight, bias, (True, True, True))
    for _ in range(20):
        fn()
    device_api.synchronize()
    begin = time.perf_counter()
    for _ in range(50):
        fn()
    device_api.synchronize()
    elapsed_ms = (time.perf_counter() - begin) * 1000 / 50
    print(json.dumps({"status": "MEASURED", "impl": args.impl, "direction": args.direction,
                      "shape": [4, args.n], "dtype": args.dtype, "latency_ms": elapsed_ms,
                      "warmup": 20, "iters": 50, "torch": torch.__version__, "device": args.device}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--impl", choices=("custom", "native", "flaggems"), default="custom")
    parser.add_argument("--direction", choices=("forward", "backward"), default="forward")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--n", type=int, default=127)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only-impl", choices=("custom", "native", "flaggems"))
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    failed = False
    for n in (127, 768, 5000):
        for dtype in ("float32", "float16", "bfloat16"):
            for impl in ((args.only_impl,) if args.only_impl else ("custom", "native", "flaggems")):
                for direction in ("forward", "backward"):
                    result = subprocess.run([sys.executable, __file__, "--worker", "--n", str(n),
                        "--dtype", dtype, "--impl", impl, "--direction", direction,
                        "--device", args.device], timeout=240)
                    failed |= result.returncode != 0
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
