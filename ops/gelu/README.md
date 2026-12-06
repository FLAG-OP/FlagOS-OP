# gelu-op: `aten::gelu` 多平台实现

> 按 FlagOS-OP 算子模板交付（issue #55）。GELU（none/tanh 双模式）+ 解析 backward；FlagFix #5867 迁移记录。
> 当前硬件平台: thead-ppu（PPU-ZW810E）与昆仑芯 P800；平台绑定、
> 注册键和验证等级分别记录，不把单平台结论外推。

## 一页看全

| 项 | 值 |
|---|---|
| 算子 | `aten::gelu` |
| 平台 | thead-ppu（C2）/ Kunlunxin P800 FlagGems 5.0（C1 forward） |
| 路线 | A1 · Triton 自研 |
| 生产实现 | thead: 裸 Triton fwd+bwd；P800: FlagGems `pointwise_dynamic` forward |
| 关键结论 | thead 8192² fp16 1.088x 原生；P800 2048² tanh 1.51–1.67x 原生 |
| 验证 | thead C2 证据保持不变；P800 kernel 148、黄金 360/360、C1 6/6 |

## 快速开始

```bash
cd ops/gelu
python3 example.py thead-ppu                       # 三层一键
python3 script/gen_golden.py --device cpu          # 黄金生成
python3 script/check_accuracy.py --impl triton --device cuda:6
python3 script/bench_perf.py --device cuda:6 --json-out reports/perf.json

# 昆仑芯 P800 FlagGems 5.0（单卡测试可用 GELU_TEST_DEVICE=cuda:0）
GELU_TEST_DEVICE=cuda:0 python3 example.py p800-kunlunxin-gems5
python3 script/check_accuracy.py --impl triton --platform kunlunxin \
  --device cuda:0
python3 script/bench_perf.py --platform kunlunxin --device cuda:0 \
  --json-out reports/perf_gelu_p800.json
```

平台绑定（redispatch 键/注册键/平台分化）见 [PLATFORM.md](PLATFORM.md)，
多平台合并步骤见 [MERGE.md](MERGE.md)；
完整验证矩阵与证据见 [REPORT.md](REPORT.md)。
