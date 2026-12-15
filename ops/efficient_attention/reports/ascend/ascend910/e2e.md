# efficient_attention · ascend910 · 端到端

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_product_efficient_attention（函数直调，BHSD）+ max_seqlen/philox 契约。

证据等级 **C1**，审阅状态 **complete-pending-review**。

- **端到端** kernel/op/framework 三层全绿 + 探针 a1_registered 直调六返回值入口（fp16/bf16/fp32/causal fp16 数值通过）；原生路径 CPU fallback NotImplementedError 保留对照；dropout/packed/window/SQ≠SK bottom-right 显式拒绝（范围登记）（[来源](../../../REPORT.md#original-report)）
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [ops/efficient_attention/REPORT.md](../../../REPORT.md)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
