#!/usr/bin/env python3
"""真武 810E embedding_backward 原生回退复验探针（issue #87, 2026-12-23）。

背景: FlagGems 5.4.0 的 ``aten::embedding_backward`` kernel 在 autograd 引擎
反向场景下对被 gather 的行返回未初始化内存（垃圾值逐次运行不同），运行时修复
将该 host 条目移出注册集（``_NATIVE_FALLBACK_PROFILES``），使算子保持原生
composite 路径。本探针在真机上复验修复后的行为边界:

  - forward        候选 embedding 前向 vs CPU 参考（逐位）;
  - backward_engine   autograd 引擎反向: 重复索引 + padding_idx +
                      scale_grad_by_freq，梯度 vs CPU 参考逐位一致且有限;
  - repeated_index    重度重复索引（计数放大路径）逐位一致;
  - padding           padding_idx 行梯度恒为 0;
  - finiteness        梯度全部有限;
  - multiprocess      spawn 子进程各跑一遍 backward_engine（引擎线程上下文）;
  - observability     status()["native_fallbacks"] 记录该回退。

用法::

  CUDA_VISIBLE_DEVICES=14 python3 probes/thead_ppu_embedding_regress.py
  CUDA_VISIBLE_DEVICES=14 python3 probes/thead_ppu_embedding_regress.py --item backward_engine

输出: probes/out/thead_ppu_embedding_regress.json（非零退出码 = 存在失败项）。
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "probes" / "out" / "thead_ppu_embedding_regress.json"
ITEMS = ["forward", "backward_engine", "repeated_index", "padding",
         "finiteness", "multiprocess", "observability"]

V = 32   # num_weights
D = 16   # embedding dim


def _cpu_reference(ids, padding_idx=0, scale_grad_by_freq=True):
    """Native CPU reference for (out, grad_weight); exact in fp32 gather/add."""
    import torch
    weight = _weight_cpu().requires_grad_(True)
    out = torch.nn.functional.embedding(ids, weight, padding_idx=padding_idx,
                                        scale_grad_by_freq=scale_grad_by_freq)
    grad = torch.autograd.grad(out.sum(), weight)[0]
    return out.detach(), grad


def _weight_cpu():
    import torch
    values = [math.sin(i * 0.37 + 0.19) * 0.1 for i in range(V * D)]
    return torch.tensor(values, dtype=torch.float32).reshape(V, D)


def _ids():
    import torch
    return torch.tensor([[1, 1, 3], [2, 0, 4]])


def _chain(ids, padding_idx=0, scale_grad_by_freq=True):
    import torch
    weight = _weight_cpu().to("cuda:0").requires_grad_(True)
    ids = ids.to("cuda:0")
    out = torch.nn.functional.embedding(ids, weight, padding_idx=padding_idx,
                                        scale_grad_by_freq=scale_grad_by_freq)
    grad = torch.autograd.grad(out.sum(), weight)[0]
    torch.cuda.synchronize()
    return out.detach(), grad


def _report(name, ok, detail):
    return {"item": name, "ok": bool(ok), "detail": detail}


def item_forward(results):
    import torch
    ref_out, _ = _cpu_reference(_ids())
    out, _ = _chain(_ids())
    results.append(_report("forward", torch.equal(out.cpu(), ref_out),
                           f"max_diff={(out.cpu() - ref_out).abs().max().item():.3e}"))


def item_backward_engine(results):
    import torch
    _, ref_grad = _cpu_reference(_ids())
    out, grad = _chain(_ids())
    diff = (grad.cpu() - ref_grad).abs().max().item()
    results.append(_report("backward_engine", torch.equal(grad.cpu(), ref_grad),
                           f"max_diff={diff:.3e}"))


def item_repeated_index(results):
    import torch
    ids = torch.tensor([[1, 1, 1, 3, 3], [3, 3, 3, 0, 2]])
    _, ref_grad = _cpu_reference(ids)
    out, grad = _chain(ids)
    results.append(_report("repeated_index", torch.equal(grad.cpu(), ref_grad),
                           f"max_diff={(grad.cpu() - ref_grad).abs().max().item():.3e}"))


def item_padding(results):
    import torch
    ids = torch.tensor([[1, 1, 3], [2, 0, 4]])
    _, ref_grad = _cpu_reference(ids, padding_idx=0)
    _, grad = _chain(ids, padding_idx=0)
    pad_row_zero = bool((grad[0] == 0).all())
    results.append(_report("padding", pad_row_zero and torch.equal(grad.cpu(), ref_grad),
                           f"padding_row_zero={pad_row_zero}"))


def item_finiteness(results):
    import torch
    ids = torch.tensor([[1, 1, 3, 7], [2, 0, 4, 9]])
    _, grad = _chain(ids)
    finite = bool(torch.isfinite(grad).all())
    results.append(_report("finiteness", finite, f"all_finite={finite}"))


def _worker(ids_list, padding_idx, scale_grad_by_freq, queue):
    try:
        import torch
        import flag_gems
        flag_gems.enable()
        ids = torch.tensor(ids_list)
        _, ref_grad = _cpu_reference(ids, padding_idx=padding_idx,
                                     scale_grad_by_freq=scale_grad_by_freq)
        out, grad = _chain(ids, padding_idx=padding_idx,
                           scale_grad_by_freq=scale_grad_by_freq)
        ok = torch.equal(grad.cpu(), ref_grad) and bool(torch.isfinite(grad).all())
        queue.put({"ok": bool(ok), "pid": None, "hits": None})
    except Exception as exc:
        queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def item_multiprocess(results):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_worker,
                         args=(_ids().tolist(), 0, True, queue)) for _ in range(3)]
    for p in procs:
        p.start()
    got = [queue.get(timeout=300) for _ in procs]
    for p in procs:
        p.join(timeout=60)
    ok = all(g.get("ok") for g in got) and len(got) == 3
    results.append(_report("multiprocess", ok, f"workers={got}"))


def item_observability(results):
    import flagos_op
    status = flagos_op.status()
    fallbacks = status.get("native_fallbacks", [])
    results.append(_report("observability", "embedding_backward" in fallbacks,
                           f"native_fallbacks={fallbacks}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item", choices=ITEMS + ["all"], default="all")
    args = parser.parse_args()
    import torch
    import flag_gems
    import flagos_op
    flag_gems.enable()
    assert flagos_op.status().get("profile") == "thead-ppu-c2", \
        f"profile mismatch: {flagos_op.status().get('profile')}"

    results = []
    selected = ITEMS if args.item == "all" else [args.item]
    for name in selected:
        fn = globals().get(f"item_{name}")
        if fn is None:
            results.append(_report(name, False, "no implementation"))
            continue
        try:
            fn(results)
        except Exception:
            results.append(_report(name, False, traceback.format_exc()[-500:]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {"device": "thead-ppu-c2", "torch": torch.__version__,
               "flag_gems": __import__("flag_gems").__version__,
               "flagos_op": flagos_op.status().get("versions", {}),
               "results": results}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    failed = [r["item"] for r in results if not r["ok"]]
    print(json.dumps({"passed": len(results) - len(failed), "failed": failed,
                      "output": str(OUT)}, ensure_ascii=False))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
