# dropout · 性能

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>Triton（P800 随机分支委托原生）；P800 随机分支委托原生 dropout：Triton Philox 流与 bf16 store 未通过统计… | [cambricon](cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| 性能 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.dropout.reference=0.384936 ms（2026-10-26T03:24:08.742858+00:00）；ops.… | [cambricon](cambricon/cambricon/performance.md)<br>历史基线；ops.dropout.reference=0.563274 ms（2026-09-23T04:06:44.578632+00:00）；ops.… | — | — |
| 端到端 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。PASS（等价 torch API 子进程） | [cambricon](cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS | — | — |
| 证据等级 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [cambricon](cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未列入候选包 | [cambricon](cambricon/cambricon/README.md)<br>未列入候选包 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 性能分册: dropout

### 1. 口径

8192×8192 fp16，p=0.5，train=True；warmup 20 + iters 100 +
`torch.mlu.synchronize`。用例登记 `common/perf_registry.py`（`ops.dropout`）。

```bash
python3 script/bench_perf.py --device mlu --impl triton
python3 scripts/perf_run.py --device cambricon --pattern ops.dropout
```

### 2. 结果（MLU590-M9）

| 实现 | 延迟 | 有效带宽 | 相对自研 |
|---|---|---|---|
| 自研 Triton（Philox） | 2.785 ms | 96 GB/s | 1.00x |
| FlagGems `ops.dropout` | 2.960 ms | 90 GB/s | 0.94x |
| torch 级 | 0.563 ms | 476 GB/s | 4.95x |
| reference（原生） | **0.563 ms** | 476 GB/s | 4.95x |

### 3. 分析

- 该 shape 下瓶颈是 **RNG 生成**而非访存：原生使用硬件优化 RNG，
  Triton 用 `tl.philox` 计数器 RNG，逐元素生成 32-bit 随机数。
- 单独计时显示 kernel 本体 2.785ms，`_philox_seed_offset` 仅 ~0.04µs/次，
  可忽略——瓶颈在 kernel 内。
- FlagGems `dropout` 采用同机制，实测 2.96ms，自研略快 ~6%。
- 优化方向: 提高 UNROLL、一次 philox 覆盖更多元素、减少 mask 分支。

### 4. 基线

入库基线 `ops.dropout.triton` 写入
[perf/baselines/cambricon.json](../../../perf/baselines/cambricon.json)。

### P800（p800-kunlunxin）复验（2026-10-26）

环境：torch 2.9.0+cu129 / torch_xmlir 1.0.0.1 / Triton 3.6.0 / FlagGems 4.2.1rc0；benchmark 使用空闲物理 P800（逻辑 `cuda:1`），run C 建基线、run D 复核，所有用例偏差 ≤5.9%（0.005 ms 级分配/元数据用例绝对差 <2 µs）。口径与 MLU 相同（warmup 20 + iters 100 + 设备同步）。

| 实现 | 延迟 (ms) |
|---|---:|
| reference | 0.385 |
| torch | 0.385 |
| triton | 0.385 |

自研 Triton 0.385 ms = 原生 0.385 ms（1.00x）；P800 随机分支委托原生，channels_last 已还原。

基线已写入 `perf/baselines/p800-kunlunxin.json`；`python3 scripts/perf_compare.py --device p800-kunlunxin` → **OK**（FAIL 0 / WARN 0 / NEW 0）。

</details>
