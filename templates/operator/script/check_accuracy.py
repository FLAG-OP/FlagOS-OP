#!/usr/bin/env python3
"""精度测试: 读黄金数据 → 跑候选实现 → 按规格容差判定。

用法:
  python3 script/check_accuracy.py --impl reference --device cpu
  python3 script/check_accuracy.py --impl triton --device cuda:0
"""
from __future__ import annotations

import argparse
import importlib.util
import hashlib
import json
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parents[1]

IMPLS = {
    "reference": ("reference.py", "my_op_reference"),
    "torch": ("kernel/torch_level.py", "my_op_torch"),
    "triton": ("kernel/triton_level.py", "my_op_triton"),
}


def _load(path: str, entry: str):
    spec = importlib.util.spec_from_file_location(
        path.replace("/", "_")[:-3], HERE / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, entry)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--impl", default="reference",
                    help="reference | torch | triton | <相对路径>:<入口函数>")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--golden", default=str(HERE / "goldendata"))
    args = ap.parse_args()

    if ":" in args.impl:
        path, entry = args.impl.split(":")
    else:
        path, entry = IMPLS[args.impl]
    fn = _load(path, entry)

    idx = json.loads((Path(args.golden) / "index.json").read_text())
    if not idx.get("files"):
        raise ValueError("黄金索引为空，请先生成至少一个用例")
    if "metric" in idx and "tolerance" in idx:
        metric = idx["metric"]
        tol = idx["tolerance"]
    else:
        # 历史索引未存规格，沿用本算子默认规格的判据。
        gspec = yaml.safe_load((HERE / "goldendata/inputs_spec.yaml").read_text())
        metric = gspec.get("metric", "pointwise_abs")
        tol = gspec["tolerance"]
    if metric not in ("pointwise_abs", "relative"):
        raise ValueError(f"未知 metric={metric!r}")

    paths = [(Path(args.golden) / f["file"]).resolve() for f in idx["files"]]
    if len(set(paths)) != len(paths):
        raise ValueError("黄金索引包含重复文件路径")

    n_pass = n_fail = 0
    worst = {"case": "", "dtype": "", "abs": 0.0, "rel": 0.0}
    print(f"{'case':12s} {'dtype':10s} {'abs_err':>10s} {'rel_err':>10s} 判定")
    print("-" * 56)
    for f in idx["files"]:
        data_path = Path(args.golden) / f["file"]
        digest = hashlib.sha256(data_path.read_bytes()).hexdigest()[:16]
        if digest != f["sha256_16"]:
            raise ValueError(f"黄金文件校验失败: {data_path}")
        d = torch.load(Path(args.golden) / f["file"], weights_only=False)
        ins = [t.to(args.device) for t in d["inputs"]]
        candidate = fn(*ins)
        if candidate.dtype != d["expected"].dtype:
            raise ValueError(f"输出 dtype 不一致: {candidate.dtype} != "
                             f"{d['expected'].dtype}")
        out = candidate.float().cpu()
        exp = d["expected"].float()
        if out.shape != exp.shape:
            raise ValueError(f"输出形状不一致: {out.shape} != {exp.shape}")
        same_nonfinite = (
            torch.equal(torch.isnan(out), torch.isnan(exp))
            and torch.equal(torch.isposinf(out), torch.isposinf(exp))
            and torch.equal(torch.isneginf(out), torch.isneginf(exp)))
        finite = torch.isfinite(exp)
        abs_err = ((out[finite] - exp[finite]).abs().max().item()
                   if finite.any() else 0.0)
        scale = exp[finite].abs().max().item() if finite.any() else 0.0
        rel_err = abs_err / max(scale, 1e-12)
        if metric == "pointwise_abs":
            limit = tol["pointwise_abs"][d["dtype"]]
            ok = same_nonfinite and abs_err <= limit
        elif metric == "relative":
            ok = same_nonfinite and rel_err <= tol["relative"]
        else:
            raise ValueError(f"未知 metric={metric!r}")
        n_pass, n_fail = n_pass + ok, n_fail + (not ok)
        if abs_err >= worst["abs"]:
            worst.update(case=d["case"], dtype=d["dtype"],
                         abs=abs_err, rel=rel_err)
        print(f"{d['case']:12s} {d['dtype']:10s} {abs_err:>10.2e} "
              f"{rel_err:>10.2e} {'✓' if ok else '✗'}")
    print("-" * 56)
    print(f"结论: {n_pass} pass / {n_fail} fail · 最差 {worst['case']}"
          f"({worst['dtype']}) abs={worst['abs']:.2e} rel={worst['rel']:.2e}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
