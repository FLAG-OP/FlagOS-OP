# 算子总体报告: spmm（aten::_sparse_mm）

> 交付批次: issue #57（平头哥真武 810E, P0/P1-1124 台账）· 2026-11-25/26
> 设备: PPU-ZW810E（真武 810E, 卡 6, ppu-smi 空闲确认） · 环境: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 本页是验证矩阵汇总; 使用入口见 README, 平台绑定见 PLATFORM, 实验数据在 reports/。

## 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · index_add 组合自建 | kernel/thead_ppu.py + kernel/torch_level.py | index_add 组合自建（COO gather + fp32 累加; COO 组合反向） | ✅ |

## 验证矩阵（2026-11-25/26, 真机 卡 6）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py thead-ppu` | ✅ |
| op 层 | `test/op_level.py thead-ppu` | ✅ |
| 应用层 | `test/framework_level.py thead-ppu` | ✅ |
| 黄金 | `script/check_accuracy.py` | native: spmm: native @ cuda:6 24 / 24 PASS, worst=9.533e-04 |
| 性能 | `script/bench_perf.py` | 见 [reports/performance.md](reports/performance.md) |

## 证据等级

- 当前: **C1**（framework 层 mini consumer 基线/注入双跑, 恒等/梯度对拍;
  mini consumer 只能支撑 C1——docs/testing.md 证据等级表）。
- **目标镜像复验（2026-11-28, thead-ppu-c2 锁定栈 torch 2.11.0）**: 三层
  全绿复跑（kernel/op/framework 3/3 PASS; baseline_calls=0 /
  injected_calls=10; out_diff 2.2e-8, grad_diff ~1e-11, 2 层 GCN
  consumer）——交付路径在目标镜像大版本（2.10→2.11）下行为一致。
  C2 栈上原生 CSR SpMM 缺口同步复现（隔离探针 C++ abort rc=-6, 原始
  JSON 见 [目标栈探针](../../probes/out/thead_dense_p0_probe_full_c2stack_2026-11-28.json)）。
- **算子训练步验收（2026-12-01）已完成**。真武目标栈上使用同一初始权重，
  比较一次 forward/loss/backward/Adam 更新。loss 相同，梯度相对误差
  `1.31e-7`，更新量相对误差 `9.54e-4`。完整训练步均值为基线
  `0.625 ms`、注入 `0.881 ms`，峰值显存 `3.54/4.82 MiB`。
  计数分段为基线 0、注入更新 1、预热 3、测速 20，均已断言。
  [原始报告](research/gowalla/train_closure_report.json) 记录采集代码
  `8200c89`，复现入口见 [训练步说明](research/gowalla/README.md)。
- **消费方集成仍待开展**。Torch-FL/FlagScale 的完整 Gowalla 训练归后续
  集成，入口、模型和环境由消费方提供。小训练步支撑算子训练验收和 C1，
  真实消费方 C2 的命中与输出仍需单独取证。
  [集成清单](reports/gowalla-c2-runbook.md) 保留已知前置条件和执行步骤。

## 遗留与边界

- inference_mode 下注册零命中（known-issues #19.3, Autograd* 键通病）——
  如实登记为平台边界, 不影响 grad/no_grad 口径拦截。
- 平台分化与绑定结论逐条见 [PLATFORM.md](PLATFORM.md)。
