# efficient_attention · 测试

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_pro… | — | — | — | — | — |
| Kernel | [ascend910](ascend/ascend910/test-report.md)<br>✅ 六返回值契约 / fp64 判卷（fp16 out 3.3e-4、bf16 3.2e-3、fp32 3.7e-7；反向 dq/dk/dv fp64 对… | — | — | — | — | — |
| Op | [ascend910](ascend/ascend910/test-report.md)<br>✅ 双键三口径拦截（grad/no_grad/inference 各命中）、调度路径记录 | — | — | — | — | — |
| Framework | [ascend910](ascend/ascend910/test-report.md)<br>✅ mini self-attention 直接消费六返回值入口；out_rel 4.3e-4；梯度链路有限 | — | — | — | — | — |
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

## 测试报告: efficient_attention（2026-12-10, issue #73 收尾）

| 层级 | 结果 |
|---|---|
| kernel | ✅ 六返回值契约 / 三 dtype + causal / 反向 fp64 对拍 / 哨兵 / 边界拒绝（dropout、packed、window、SQ≠SK br）/ scale 生效 |
| op | ✅ 双键三口径拦截（grad/no_grad/inference 各命中）；调度路径记录；注册前原生 `NotImplementedError` 对照保留 |
| framework | ✅ mini self-attention 直接消费六返回值入口（out_rel 4.3e-4，续写 4.2e-4），梯度链路有限 |
| 探针 | ✅ `probes/ascend910_attention_probe.py::a1_registered` fp16/bf16/fp32/causal 全部数值通过（rel≤5e-2） |

命令见 README。原始 JSON: `probes/out/ascend910_attention_probe.json`
（`a1_registered` 项；`native` 项保留适配前 NotImplementedError 基线）。

</details>
