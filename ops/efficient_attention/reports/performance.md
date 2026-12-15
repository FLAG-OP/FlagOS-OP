# efficient_attention · 性能

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_pro… | — | — | — | — | — |
| 性能 | [ascend910](ascend/ascend910/performance.md)<br>历史基线；ops.efficient_attention.a1=0.29437 ms（2026-12-10T06:31:31.649752+00:00）；… | — | — | — | — | — |
| 端到端 | [ascend910](ascend/ascend910/e2e.md)<br>kernel/op/framework 三层全绿 + 探针 a1_registered 直调六返回值入口（fp16/bf16/fp32/causal fp… | — | — | — | — | — |
| 证据等级 | [ascend910](ascend/ascend910/e2e.md)<br>C1 | — | — | — | — | — |
| 验收 / 审阅 | [ascend910](ascend/ascend910/README.md)<br>complete-pending-review | — | — | — | — | — |
| 随包发布 | [ascend910](ascend/ascend910/README.md)<br>未列入候选包 | — | — | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 性能分册: efficient_attention（2026-12-10）

- 中央性能基线（复审 #81 三轮后）：`ops.efficient_attention.a1` 已登记
  `common/perf_registry.py`（**仅 ascend910 profile 入选**）；基线
  **0.294 ms**（干净树采集，git_commit `78d630b`），同环境独立复跑
  **0.257 ms（-12.6%）→ OK，FAIL 0 / WARN 0 / NEW 0**。
- Attention 专属对比报告：
  `probes/out/ascend910_efficient_attention_perf_compare.md`
  （公共 `probes/out/ascend910_perf_compare_gate.md` 保持 #72/#74 原
  52 条结果上下文）。
- 底层 FlagGems efficient SDPA 的算子级性能另见
  `probes/out/ascend910_attention_probe.json` 的 flaggems 项。

</details>
