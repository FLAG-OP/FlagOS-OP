# matmul · thead-ppu-c2 · 端到端

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 native 委托（分形态组合反向）。

证据等级 **C2-routing-boundary**，审阅状态 **PASS**。

- **端到端** 2026-12-01 复测仅确认路由边界。两模型的 worker 和生成阶段均为零命中，独立定向探针逐位相等（[来源](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 date, verdict.routing_boundary, models.*）
- **证据等级** C2-routing-boundary

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [ops/matmul/reports/e2e_vllm_c2_thead-ppu-c2.json](../../e2e_vllm_c2_thead-ppu-c2.json)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 生成阶段与预热的区分

[2026-12-01 的复测原件](../../e2e_vllm_c2_thead-ppu-c2.json)按模型分别给出 worker 计数和生成窗口计数。下表的秒数来自 `models.*.latency_s`，仅用于复核这两次引擎运行。

| 模型 | worker 总命中 | 生成阶段命中 | 基线与注入 token | 基线用时（秒） | 注入用时（秒） |
|---|---:|---:|---|---:|---:|
| tiny-llama | 0 | 0 | 逐位一致 | 0.2717 | 0.3377 |
| tiny-gpt2 | 0 | 0 | 逐位一致 | 0.2717 | 0.4448 |

两模型的 worker 和生成阶段均为零命中，独立定向探针逐位相等。定向探针详见 `engine_probe.bitwise_match.matmul`，探针与生成阶段分开计数。这里保留 `C2-routing-boundary`，不由引擎耗时推算算子加速比。
