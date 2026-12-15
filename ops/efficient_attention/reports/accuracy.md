# efficient_attention · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_pro… | — | — | — | — | — |
| 黄金 | [ascend910](ascend/ascend910/accuracy.md)<br>算子历史使用说明记录 NPU 黄金校验 162/162，未据此推断其他环境覆盖 | — | — | — | — | — |
| 精度 | [ascend910](ascend/ascend910/accuracy.md)<br>CPU fp64 参考，输出相对误差 fp16 无掩码 3.3e-4、因果 3.2e-4，bf16 3.2e-3，fp32 3.7e-7 | — | — | — | — | — |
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

## 精度分册: efficient_attention（2026-12-10, issue #73 收尾）

判卷: CPU fp64 参考（attention GEMM/乘加放大档 rel 5e-2；LSE 自然对数）。

| 项 | fp16 | bf16 | fp32 |
|---|---|---|---|
| output rel（无 mask/causal） | 3.3e-4 / 3.2e-4 | 3.2e-3 | 3.7e-7 |
| LSE rel（自然对数） | ~1.1e-7 | ~1.2e-7 | ~1.1e-7 |
| 反向 dq/dk/dv（vs fp64） | ≤1e-2 档 | — | ≤1e-5 档 |

哨兵: 同输入确定性 + 输入敏感 ✅；scale 参数生效 ✅。

</details>
