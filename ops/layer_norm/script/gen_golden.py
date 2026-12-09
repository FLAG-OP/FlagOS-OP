"""Generate reproducible CPU-only golden tensors and SHA-256 manifest."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
import yaml
from ops.layer_norm.reference import mathematical_reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference", choices=("native_aten", "fp32_math"), default="native_aten")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    spec = yaml.safe_load((root / "goldendata/inputs_spec.yaml").read_text())
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    old_manifest = destination / "manifest.json"
    if old_manifest.exists():
        previous = json.loads(old_manifest.read_text()).get("reference", "native_aten")
        if previous != args.reference:
            raise ValueError("Use a separate golden directory for a different reference")
    manifest = []
    for i, (case, dtype_name, seed) in enumerate(itertools.product(spec["cases"], spec["dtypes"], spec["seeds"])):
        torch.manual_seed(seed)
        dtype = getattr(torch, dtype_name)
        x = torch.randn(case["shape"]).to(dtype).requires_grad_()
        w = torch.randn(case["normalized_shape"]).to(dtype).requires_grad_()
        b = torch.randn_like(w).requires_grad_()
        dy = torch.randn_like(x)
        if args.reference == "fp32_math":
            # Preserve quantized inputs, compute the whole graph in FP32, then
            # cast every final output/statistic/gradient back to the input dtype.
            rx, rw, rb = [t.detach().float().requires_grad_() for t in (x, w, b)]
            y, mean, rstd = mathematical_reference(rx, case["normalized_shape"], rw, rb, spec["eps"])
            y.backward(dy.float())
        else:
            rx, rw, rb = x, w, b
            y, mean, rstd = torch.ops.aten.native_layer_norm.default(x, case["normalized_shape"], w, b, spec["eps"])
            y.backward(dy)
        tensors = {"x": x.detach(), "w": w.detach(), "b": b.detach(), "dy": dy,
                   "y": y.detach().to(dtype), "mean": mean.detach().to(dtype), "rstd": rstd.detach().to(dtype),
                   "dx": rx.grad.to(dtype), "dw": rw.grad.to(dtype), "db": rb.grad.to(dtype)}
        path = destination / f"case-{i:03d}.pt"
        torch.save(tensors, path)
        manifest.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "normalized_shape": case["normalized_shape"], "dtype": dtype_name,
                         "seed": seed, "eps": spec["eps"]})
    (destination / "manifest.json").write_text(json.dumps({"torch": torch.__version__, "reference": args.reference, "cases": manifest}, indent=2))
    print(json.dumps({"generated": len(manifest), "device": "cpu", "reference": args.reference}))


if __name__ == "__main__":
    main()
