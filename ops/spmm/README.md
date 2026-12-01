# spmm-op: `aten::_sparse_mm` 平头哥真武 810E（thead-ppu）实现

> 按 FlagOS-OP 算子模板交付（issue #57）。CSR × dense（torch.sparse.mm 入口; Gowalla 训练链路消费位）。
> 当前硬件平台: thead-ppu（PPU-ZW810E ×16, CUDA 兼容层直曝 cuda:N）；
> 小型训练步验收已完成，证据等级为 C1。真实 Torch-FL/FlagScale 消费方集成见 [集成清单](reports/gowalla-c2-runbook.md)。

## 一页看全

| 项 | 值 |
|---|---|
| 算子 | `aten::_sparse_mm` |
| 平台 | thead-ppu（PPU-ZW810E; torch 2.10.0 / triton 3.6.0） |
| 路线 | A1 · index_add 组合自建 |
| 生产实现 | index_add 组合自建（COO gather + fp32 累加; COO 组合反向） |
| 关键结论 | 原生 cusparse 缺口实锤（冷启动失败/fp16 缺口/C++ abort）→ 自建；fp64 独立判卷 worst 8.5e-3 rel；GCN 消费 8 次 |
| 验证 | 三层全绿 + 黄金 native: spmm: native @ cuda:6 24 / 24 PASS, worst=9.533e-04 + framework 消费取证（2026-11-25/26） |

## 快速开始

```bash
cd ops/spmm
python3 example.py thead-ppu                       # 三层一键
python3 script/gen_golden.py --device cpu          # 黄金生成
python3 script/check_accuracy.py --impl native --device cuda:6
python3 script/bench_perf.py --device cuda:6 --json-out reports/perf.json
```

平台绑定（redispatch 键/注册键/平台分化）见 [PLATFORM.md](PLATFORM.md)；
完整验证矩阵与证据见 [REPORT.md](REPORT.md)。

## 小型训练步复现

```bash
cd research/gowalla
CUDA_VISIBLE_DEVICES=14 python3 minimal_train_closure.py --device cuda:0
```

输入由固定种子生成，CSR 形状为 `(512,512)`、特征宽度为 64。
脚本检查同初值的一次参数更新，并在预热后测量完整训练步。
[训练步说明与结果](research/gowalla/README.md) 记录误差、计数和性能。
