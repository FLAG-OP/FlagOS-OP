#!/usr/bin/env python3
"""efficient_attention 黄金生成: fp64 CPU 参考（out/lse/dq/dk/dv）。

用法: python3 script/gen_golden.py   # 输出 goldendata/data/*.pt + index.json
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "goldendata" / "data"


def _fp64_ref(q, k, v, causal, scale):
    scores = torch.einsum("bhid,bhjd->bhij", q, k) * scale
    if causal:
        sq, sk = scores.shape[-2:]
        i = torch.arange(sq)[:, None]
        j = torch.arange(sk)[None, :]
        scores = scores.masked_fill(j > i + (sk - sq), float("-inf"))
    lse = torch.logsumexp(scores, -1)
    p = torch.softmax(scores, -1)
    out = torch.einsum("bhij,bhjd->bhid", p, v)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v),
                                     torch.ones_like(out))
    return out, lse, dq, dk, dv


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.pt"):
        old.unlink()
    spec = __import__("yaml").safe_load(
        (HERE / "goldendata" / "inputs_spec.yaml").read_text())
    case = spec["cases"]["small"]
    B, S, H, D = case["B"], case["S"], case["H"], case["D"]
    index = {"op": "efficient_attention", "device": "cpu", "files": []}
    count = 0
    for dn in case["dtypes"]:
        dtype = getattr(torch, dn)
        for causal in case["causal"]:
            g = torch.Generator().manual_seed(spec["seed_base"] + count)
            q = torch.randn(B, S, H, D, generator=g).to(dtype)
            k = torch.randn(B, S, H, D, generator=g).to(dtype)
            v = torch.randn(B, S, H, D, generator=g).to(dtype)
            # 输入是 BSHD；fp64 参考在 BHSD 域计算（与实现契约一致）
            q64, k64, v64 = (t.transpose(1, 2).float().double()
                             .requires_grad_(True) for t in (q, k, v))
            scale = D ** -0.5
            out, lse, dq, dk, dv = _fp64_ref(q64, k64, v64, causal, scale)
            name = f"{count:03d}_{dn}_causal{int(causal)}.pt"
            path = OUT / name
            torch.save({"q": q, "k": k, "v": v, "causal": causal,
                        "scale": scale,
                        "expected_out": out.to(dtype),      # BHSD
                        "expected_lse": lse.float(),        # (B,H,S)
                        "expected_dq": dq.to(dtype),        # BHSD
                        "expected_dk": dk.to(dtype),
                        "expected_dv": dv.to(dtype)}, path)
            index["files"].append({"file": name, "dtype": dn,
                                   "causal": bool(causal),
                                   "shape": [B, S, H, D]})
            count += 1
    (OUT / "index.json").write_text(json.dumps(index, indent=2))
    print(f"efficient_attention golden: {count} cases -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
