# sdpa_math · thead-ppu-c2 · 端到端

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 历史 C2 使用 torch_level ATen 组合（SDPA_MATH_IMPL=torch）；dev fast 路径独立记录。

证据等级 **C2**，审阅状态 **PASS**。

- **端到端** 2026-10-28 tiny-Llama EngineCore 记录命中 20 次，8个生成 token 与同路径基线逐位一致；原件未拆分预热和生成窗计数。（[来源](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 baseline, injected.aten_hits, assertions, explicit_path）
- **证据等级** C2

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [ops/sdpa_math/reports/e2e_vllm_c2_thead-ppu-c2.json](../../e2e_vllm_c2_thead-ppu-c2.json)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。

## 历史实测复核

本节于 2026-12-15 核对仓库原件，未在设备上重跑。原件日期为 2026-10-28，软件栈归属 `thead-ppu-c2`。

| 核对项目 | 原件记录及适用边界 |
|---|---|
| 注册 | 历史 C2 使用 CUDA 成对 key 和 SDPA_MATH_IMPL=torch；显式 MATH 路径消费。thead_fast_level 不在此原件的后端验证范围。 |
| 引擎消费 | 真实 vLLM EngineCore 消费 aten::_scaled_dot_product_attention_math，记录 20 次；双方显式固定 MATH 路径，默认 flash 路由不涵盖。原件未拆分生成窗计数。 |
| 输出对照 | 固定 prompt_ids=[1,5,6,7]、seed=20260823，8个生成 token 逐位一致；局部浮点误差未记录。 |
| 耗时 | 历史双跑全流程 elapsed_s baseline 54.506 / injected 53.405；包括引擎初始化，缺重复采样，不作为算子延迟或加速比。 |

原件为 [sdpa_math C2 JSON](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 `baseline, injected.aten_hits, assertions, explicit_path`。实现说明见[历史叙述报告](../../thead-ppu-c2.md)第 5 节。该实验固定同一 MATH 路径，不证明默认 flash 路径消费本算子。

该记录证明历史源码路径的引擎消费与 token 对照。局部 dtype/shape 覆盖、梯度、三层独立测试、黄金数据及安装版验收分别维护，不能由模型输出一致推断全部通过。
