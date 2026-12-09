"""Verify hashed golden forward/statistics and custom backward tensors."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from ops.layer_norm.kernel.api import native_layer_norm, native_layer_norm_backward, initialize_device
from ops.layer_norm.test.kernel_level import TOLERANCES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--expected-reference", choices=("native_aten", "fp32_math"))
    args = parser.parse_args()
    root = Path(args.golden)
    manifest = json.loads((root / "manifest.json").read_text())
    reference = manifest.get("reference", "native_aten")
    if args.expected_reference and reference != args.expected_reference:
        raise ValueError(f"Expected {args.expected_reference} golden data, got {reference}")
    initialize_device(args.device)
    for case in manifest["cases"]:
        path = root / case["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case["sha256"], "Golden file checksum mismatch"
        cpu = torch.load(path, map_location="cpu", weights_only=True)
        x, w, b, dy = [cpu[name].to(args.device) for name in ("x", "w", "b", "dy")]
        y, mean, rstd = native_layer_norm(x, case["normalized_shape"], w, b, case["eps"])
        dx, dw, db = native_layer_norm_backward(dy, x, case["normalized_shape"], mean, rstd, w, b)
        atol, rtol = TOLERANCES[x.dtype]
        for name, actual in zip(("y", "mean", "rstd", "dx", "dw", "db"), (y, mean, rstd, dx, dw, db)):
            torch.testing.assert_close(actual.cpu(), cpu[name], atol=atol, rtol=rtol)
        print(json.dumps({"case": case["file"], "status": "PASS"}), flush=True)
    print(json.dumps({"golden_cases": len(manifest["cases"]), "reference": reference,
                      "criterion": "fixed_development_atol_rtol", "status": "PASS"}))


if __name__ == "__main__":
    main()
