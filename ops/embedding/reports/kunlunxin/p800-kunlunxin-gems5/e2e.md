# embedding · p800-kunlunxin-gems5 · 端到端

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 原生 row-gather 与反向补偿。

证据等级 **C2**，审阅状态 **未声明**。

- **端到端** 真实 vLLM 双跑 2026-10-29（random-qwen3-tiny），输出逐位一致，embedding 命中 19（[来源](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，定位 engine, model, counts, sdpa.calls, output_match）
- **证据等级** C2

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 2026-10-29 真实引擎记录

原件为 [共享vLLM JSON](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，顶层profile与本环境一致。

| 项目 | baseline / injected 对照 | 原件字段 |
|---|---|---|
| 消费者 | vLLM，random-qwen3-tiny | engine、model |
| 输出 | output_match=true | output_match |
| 实际调用 | embedding=19，sdpa_math=9 | counts |
| 总耗时 | 22.9891秒 / 26.5759秒 | latency_s |

两算子联合注入，耗时包含完整实验流程，不能换算为embedding独立加速比。该JSON未给embedding输入dtype/shape、分阶段命中、三层测试或独立黄金结果。另据[本栈兼容复测报告](../../../../../docs/flaggems5-p800-retest.md)第2节，5.0侧确已复测三dtype的20前向、6反向、A1与174项黄金，不能用sdpa.grad冒充embedding梯度。C2沿用原有登记，安装版仍需独立验证。
