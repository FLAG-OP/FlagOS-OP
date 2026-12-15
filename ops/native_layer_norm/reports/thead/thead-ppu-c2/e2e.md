# native_layer_norm · thead-ppu-c2 · 端到端

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 native 委托（native_layer_norm_backward 反向）。

证据等级 **C2**，审阅状态 **PASS**。

- **端到端** 2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 0 / worker总 0 次，tiny-GPT-2 生成窗 85 / worker总 95 次。（[来源](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 models.*.generation_window_hits, engine_worker_hits, output_match, tokens_*; hit_attribution.by_pid）
- **证据等级** C2

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [ops/native_layer_norm/reports/e2e_vllm_c2_thead-ppu-c2.json](../../e2e_vllm_c2_thead-ppu-c2.json)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。

## 历史实测复核

本节于 2026-12-15 核对仓库原件，未在设备上重跑。原件日期为 2026-12-01，软件栈归属 `thead-ppu-c2`。

| 核对项目 | 原件记录及适用边界 |
|---|---|
| 注册 | 历史 C2 在 CUDA 基键注入 aten::native_layer_norm.out；由 layer_norm 直调显式 .out 成对计数。安装包注册键和计数另需回收实机报告。 |
| 引擎消费 | 真实 vLLM EngineCore 生成窗消费；tiny-Llama 0 次、tiny-GPT-2 85 次；零命中的模型仅提供路由边界。 |
| 输出对照 | tiny-Llama 和 tiny-GPT-2 双跑各两条、每条16个生成 token 逐位一致；未提供局部浮点最大误差。 |
| 耗时 | 引擎生成观测 tiny-Llama baseline 0.2717s / injected 0.3377s，tiny-GPT-2 0.2717s / 0.4448s；无重复采样统计，不能推断算子加速比。 |

原件为 [native_layer_norm C2 JSON](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 `models.*.generation_window_hits, engine_worker_hits, output_match, tokens_*; hit_attribution.by_pid`。

该记录证明历史源码路径的引擎消费与 token 对照。局部 dtype/shape 覆盖、梯度、三层独立测试、黄金数据及安装版验收分别维护，不能由模型输出一致推断全部通过。
