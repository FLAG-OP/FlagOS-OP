"""扫描算子包导出，并在昇腾环境验证 SDPA 与 embedding 同进程注册。"""
import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_imports():
    packages = sorted(p for p in (ROOT / "ops").iterdir()
                      if p.is_dir() and not p.name.startswith("__"))
    failures = []
    for path in packages:
        try:
            module = importlib.import_module(f"ops.{path.name}")
            if not callable(getattr(module, "register_a1", None)):
                raise TypeError("缺少可调用的 register_a1 导出")
        except Exception as exc:
            failures.append(f"ops.{path.name}: {type(exc).__name__}: {exc}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"ops-packaging: {len(packages)} 个算子包导入和导出检查通过")


def check_ascend():
    import torch  # noqa: E402
    import torch_npu  # noqa: E402,F401

    # ── 1. 包态导入不冲突（原病根: 顶层 register/kernel 互相遮蔽）──
    import ops.sdpa as sdpa_pkg
    import ops.embedding as emb_pkg

    assert sdpa_pkg.PLATFORM.startswith("multi"), sdpa_pkg.PLATFORM
    from ops.sdpa.register import register_a1 as sdpa_register_a1
    from ops.embedding.register import register_a1 as emb_register_a1
    print("[1] 双算子包态导入 OK（无名字遮蔽）")

    # ── 2. 双注册同进程（原病根: e2e 三缺陷场景）──
    os.environ.setdefault("SDPA_DISPATCH_MODE", "auto")
    from ops.sdpa.kernel.auto_dispatch import install_patch, stats, reset_stats
    install_patch()
    emb_counter = {}
    emb_lib = emb_register_a1("AutogradPrivateUse1", counter=emb_counter,
                              platform="ascend910")
    print("[2] sdpa patch + embedding aten 注册 同进程 OK")

    # ── 3. 端到端消费: 两算子都被接管且数值正确 ──
    g = torch.Generator().manual_seed(3)
    F = torch.nn.functional
    reset_stats()

    # embedding 消费
    w = (torch.randn(1000, 64, generator=g) * 0.1).half().to("npu:0")
    idx = torch.randint(0, 1000, (4, 32), generator=g).to("npu:0")
    out_emb = F.embedding(idx, w)
    ref_emb = w.cpu()[idx.cpu()].to("npu:0")
    err_e = (out_emb.float() - ref_emb.float()).abs().max().item()

    # sdpa 消费（大 S 走截流原生, 小 S 走 Triton——两分支都过）
    qL = torch.randn(1, 4, 4096, 64, generator=g).half().to("npu:0")
    kL = torch.randn(1, 4, 4096, 64, generator=g).half().to("npu:0")
    vL = torch.randn(1, 4, 4096, 64, generator=g).half().to("npu:0")
    oL = F.scaled_dot_product_attention(qL, kL, vL, is_causal=True)
    qS = torch.randn(1, 4, 256, 64, generator=g).half().to("npu:0")
    kS = torch.randn(1, 4, 256, 64, generator=g).half().to("npu:0")
    vS = torch.randn(1, 4, 256, 64, generator=g).half().to("npu:0")
    oS = F.scaled_dot_product_attention(qS, kS, vS, is_causal=True)

    from ops.sdpa.reference import sdpa_reference
    rS = sdpa_reference(qS, kS, vS, None, 0.0, True, None, False)
    err_s = (oS.float() - rS.float()).abs().max().item()

    assert err_e == 0.0, f"embedding err {err_e}"
    assert err_s < 2e-2, f"sdpa 小S err {err_s}"
    assert stats["routed_native"] >= 1 and stats["routed_triton"] >= 1, stats
    assert emb_counter.get("n", 0) >= 1, \
        f"embedding 命中计数 {emb_counter.get('n', 0)} < 1（注册可能未生效）"
    print(f"[3] 双算子消费 OK: embedding err={err_e}, sdpa 小S err={err_s:.2e}, "
          f"embedding hits={emb_counter['n']}")
    print(f"    sdpa 路由: native={stats['routed_native']} "
          f"triton={stats['routed_triton']}")

    # ── 4. 单算子旧用法兼容（脚本模式 sys.path 注入）──
    r = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, sys.argv[1])\n"
         "from register import register_a1\n"
         "print('legacy-ok', register_a1.__module__)", str(ROOT / "ops" / "embedding")],
        capture_output=True, text=True, timeout=300)
    assert "legacy-ok" in r.stdout, r.stdout[-200:] + r.stderr[-200:]
    print("[4] 单算子旧用法（sys.path 注入）兼容 OK")

    print("\nPACKAGING ALL GREEN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imports-only", action="store_true", help="在 CPU 上扫描所有算子包")
    args = parser.parse_args()
    check_imports()
    if not args.imports_only:
        check_ascend()
