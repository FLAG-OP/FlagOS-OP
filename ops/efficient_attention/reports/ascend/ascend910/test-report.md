# efficient_attention · ascend910 · 测试

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_product_efficient_attention（函数直调，BHSD）+ max_seqlen/philox 契约。

证据等级 **C1**，审阅状态 **complete-pending-review**。

- **Kernel** ✅ 六返回值契约 / fp64 判卷（fp16 out 3.3e-4、bf16 3.2e-3、fp32 3.7e-7；反向 dq/dk/dv fp64 对拍）/ 哨兵 / 边界拒绝（[来源](../../../REPORT.md#original-report)，定位 明确含 ascend910 的 kernel 层 结果行）
- **Op** ✅ 双键三口径拦截（grad/no_grad/inference 各命中）、调度路径记录（[来源](../../../REPORT.md#original-report)，定位 明确含 ascend910 的 op 层 结果行）
- **Framework** ✅ mini self-attention 直接消费六返回值入口；out_rel 4.3e-4；梯度链路有限（[来源](../../../REPORT.md#original-report)，定位 明确含 ascend910 的 应用层 结果行）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
