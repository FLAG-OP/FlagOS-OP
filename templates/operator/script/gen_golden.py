#!/usr/bin/env python3
"""按 goldendata/inputs_spec.yaml 生成黄金输入与参考输出。

用法:
  python3 script/gen_golden.py                    # CPU 生成（最可信参考）
  python3 script/gen_golden.py --device cuda:0

产物: goldendata/data/<case>.pt（inputs+expected）+ index.json（含 sha256）。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parents[1]          # templates/operator/


def _load_reference():
    p = HERE / "reference.py"
    spec = importlib.util.spec_from_file_location("op_reference", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.my_op_reference


SPECIALS = {
    "zeros": (0, 8, 0.0),
    "large": (8, 16, 1e4),
    "boundary": (16, 24, None),
}


def _apply_special(t, name):
    start, end, magnitude = SPECIALS[name]
    flat = t.view(-1)
    if magnitude is None:
        magnitude = torch.finfo(t.dtype).max / 2
    flat[start:end:2] = magnitude
    flat[start + 1:end:2] = -magnitude


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", default=str(HERE / "goldendata/inputs_spec.yaml"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(HERE / "goldendata"))
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.spec).read_text())
    ref_fn = _load_reference()
    data_dir = Path(args.out) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    index = {"op": spec["op"], "device": args.device,
             "metric": spec.get("metric", "pointwise_abs"),
             "tolerance": spec["tolerance"], "files": []}
    planned = []
    names = set()
    for case in spec["cases"]:
        for shape in case["shapes"]:
            for dt_name in case["dtypes"]:
                for k in range(spec["seeds_per_case"]):
                    shape_tag = "x".join(str(dim) for dim in shape)
                    name = f"{case['name']}_{shape_tag}_{dt_name}_s{k}.pt"
                    if name in names:
                        raise ValueError(f"黄金生成路径重复: {name}")
                    names.add(name)
                    planned.append((case, shape, dt_name, name))
    for n, (case, shape, dt_name, name) in enumerate(planned):
        dt = getattr(torch, dt_name)
        seed = spec["seed_base"] + n
        g = torch.Generator().manual_seed(seed)
        dist = torch.randn if case["distribution"] == "normal" else torch.rand
        inputs = []
        for i in range(2):              # <TODO: 输入个数>
            t = dist(*shape, generator=g).to(dt) * case["scale"]
            for sp in case.get("special", []):
                _apply_special(t, sp)
            inputs.append(t.to(args.device))
        expected = ref_fn(*inputs).cpu()
        torch.save({"inputs": [t.cpu() for t in inputs],
                    "expected": expected, "shape": shape,
                    "dtype": dt_name, "seed": seed,
                    "case": case["name"]},
                   data_dir / name)
        sha = hashlib.sha256((data_dir / name).read_bytes()
                             ).hexdigest()[:16]
        index["files"].append({"file": f"data/{name}",
                               "sha256_16": sha})
    if not index["files"]:
        raise ValueError("黄金规格没有生成任何用例，请检查 cases 和 seeds_per_case")
    (Path(args.out) / "index.json").write_text(json.dumps(index, indent=2))
    print(f"[gen-golden] {len(planned)} 组 → {data_dir}（index.json 已写）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
