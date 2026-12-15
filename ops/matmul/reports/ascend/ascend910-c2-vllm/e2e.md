# matmul · ascend910-c2-vllm · 端到端

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 分形态 dot/mv/mm/bmm 组合复用厂商 GEMM（双键注册）。

证据等级 **C2-routing-boundary**，审阅状态 **complete-pending-review**。

- **端到端** 2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 10，GPT-2 生成 0 / engine总 10。生成 hits=0，仅路由边界与定向探针，不能宣称模型自然消费。维护者状态仍待审阅。（[来源](../../../../../probes/out/ascend910_dense_c2.json)，定位 collected_at, runs.*.per_op.matmul, verdicts）
- **证据等级** C2-routing-boundary

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [probes/ascend910_dense_p0_report.md](../../../../../probes/ascend910_dense_p0_report.md)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。

## 本环境历史证据复核

2026-12-15 按原件核对，本次没有运行设备实验。

| 项目 | 可核实结论与范围 |
|---|---|
| 注册 | AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode 经基键，linear 代表性分发探针与引擎注册清单互证。 |
| 实际消费 | 2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 10，GPT-2 生成 0 / engine总 10。生成 hits=0，仅路由边界与定向探针，不能宣称模型自然消费。维护者状态仍待审阅。 |
| 结果对照 | 2d/fp16 max_abs=0.00000、rel=0.00000；2d/fp32 max_abs=0.00000、rel=0.00000；broadcast/fp16 max_abs=0.00000、rel=0.00000；broadcast/fp32 max_abs=0.00000、rel=0.00000。仅该组前向对原生误差，不替代黄金或梯度判据。 |
| 性能 | 2d/fp16 A1 0.0658 / native 0.0653 ms；2d/fp32 A1 0.2109 / native 0.2101 ms；broadcast/fp16 A1 0.0816 / native 0.0249 ms；broadcast/fp32 A1 0.0819 / native 0.0658 ms。历史同步局部样本，归约退化保留，不与引擎计时混算。 |

原始探针见 [dense probe](../../../../../probes/out/ascend910_dense_p0_probe.json)，定位 `items.a1.result.matmul`。真实引擎见 [C2 JSON](../../../../../probes/out/ascend910_dense_c2.json)，定位 `runs.*.per_op.matmul`、`runs.*.probe_eval`、`runs.*.output_match`。两份最新原件均为 2026-12-09、commit `31aca47`，早期叙述中的日期和时延属于旧轮次。

最新 JSON 单次生成墙钟 SmolLM2 baseline 0.6235s / injected 24.2692s，GPT-2 6.5654s / 3.2214s。旧叙述第 7 节的 0.627/1.562s 与 0.988/0.574s 并非本轮值。这里保留差异，耗时包括采集与运行状态影响，缺乏重复统计，不据此推算本算子提速或稳定退化倍数。

本页保持既有等级与管理方待审阅状态。局部测试、黄金、梯度、安装版验收分别登记，模型输出一致不补足缺失的独立证据。
