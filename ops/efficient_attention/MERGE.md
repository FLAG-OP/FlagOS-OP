# efficient_attention · 多平台合入

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](reports/ascend/ascend910/README.md)<br>A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_pro… | — | — | — | — | — |
| dtype | [ascend910](reports/ascend/ascend910/development.md)<br>历史注册探针覆盖 fp16、bf16、fp32，含 causal 用例 | — | — | — | — | — |
| shape / 布局 | [ascend910](reports/ascend/ascend910/development.md)<br>稠密 BSHD 入口。历史测例明确检查 packed、window 和非等长反向等拒绝边界 | — | — | — | — | — |
| 注册与分发 | [ascend910](reports/ascend/ascend910/development.md)<br>AutogradPrivateUse1 与 PrivateUse1 双键，验证 grad、no_grad 和 inference_mode 三种模式 | — | — | — | — | — |
| 前向 / 反向 | [ascend910](reports/ascend/ascend910/development.md)<br>与 fp64 参考比较 dq、dk、dv，fp16 误差在 1e-2 档、fp32 在 1e-5 档，bf16 反向表格未列数值 | — | — | — | — | — |
| Kernel | [ascend910](reports/ascend/ascend910/test-report.md)<br>✅ 六返回值契约 / fp64 判卷（fp16 out 3.3e-4、bf16 3.2e-3、fp32 3.7e-7；反向 dq/dk/dv fp64 对… | — | — | — | — | — |
| Op | [ascend910](reports/ascend/ascend910/test-report.md)<br>✅ 双键三口径拦截（grad/no_grad/inference 各命中）、调度路径记录 | — | — | — | — | — |
| Framework | [ascend910](reports/ascend/ascend910/test-report.md)<br>✅ mini self-attention 直接消费六返回值入口；out_rel 4.3e-4；梯度链路有限 | — | — | — | — | — |
| 黄金 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>算子历史使用说明记录 NPU 黄金校验 162/162，未据此推断其他环境覆盖 | — | — | — | — | — |
| 精度 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>CPU fp64 参考，输出相对误差 fp16 无掩码 3.3e-4、因果 3.2e-4，bf16 3.2e-3，fp32 3.7e-7 | — | — | — | — | — |
| 性能 | [ascend910](reports/ascend/ascend910/performance.md)<br>历史基线；ops.efficient_attention.a1=0.29437 ms（2026-12-10T06:31:31.649752+00:00）；… | — | — | — | — | — |
| 端到端 | [ascend910](reports/ascend/ascend910/e2e.md)<br>kernel/op/framework 三层全绿 + 探针 a1_registered 直调六返回值入口（fp16/bf16/fp32/causal fp… | — | — | — | — | — |
| 证据等级 | [ascend910](reports/ascend/ascend910/e2e.md)<br>C1 | — | — | — | — | — |
| 验收 / 审阅 | [ascend910](reports/ascend/ascend910/README.md)<br>complete-pending-review | — | — | — | — | — |
| 随包发布 | [ascend910](reports/ascend/ascend910/README.md)<br>未列入候选包 | — | — | — | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 多平台合并流程（MERGE）— efficient_attention

首平台 ascend910（issue #73 收尾适配）。后续平台接入按七步：
黄金复用（CPU fp64 参考）→ kernel 本体（`kernel/<platform>.py` 四件套）→
`kernel/platform.py` facade 扩表 → register `_backend_for` 扩键 →
_profile 探测链 → 三层验证 → 文档/catalog 同步。边界（packed/window/
dropout/SQ≠SK bottom-right）按平台如实登记，不互相推广。

</details>
