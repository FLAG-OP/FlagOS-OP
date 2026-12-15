# spmm · ascend910 · 端到端

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 index_add 组合自建（searchsorted 行展开 + fp32 累加分块; SPMM_ASCEND_CHUNK_ELEMS; 原生 SparseCsrnpu 无 addmm kernel）。

证据等级 **C1**，审阅状态 **complete-pending-review**。

- **端到端** kernel/op/framework 三层测试全绿 + 2 层 GCN consumer 基线/注入双跑（Ascend910_9382, 2026-12-08）；Gowalla 形态小型训练步闭环：同图同权重同优化器，loss/dW/梯度 rel ≤1.9e-2，step 75.2ms vs 历史 index_add 回退 693.1ms，分块峰值 646.5MB vs 不分块 2756.0MB；真实 Gowalla 训练链入口仍待台账方提供（[来源](../../ascend910.md)）
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [ops/spmm/reports/ascend910.md](../../ascend910.md)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
