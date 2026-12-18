# sdpa_math · ascend910 · 端到端

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBackend（aten math，未启用 Triton/FlagGems）。

证据等级 **C1**，审阅状态 **未声明**。

- **端到端** 最小消费者 NPU 双跑，概率图最大绝对差 2.98e-8，全权重梯度最大绝对差 1.75e-10（[来源](../../test-report.md#original-report)，定位 3.4 应用层 / NPU 概率图及含 dprobs 的梯度）
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
