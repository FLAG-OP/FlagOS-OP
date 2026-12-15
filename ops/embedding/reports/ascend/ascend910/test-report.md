# embedding · ascend910 · 测试

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 CANN index_select 行采集委托；Triton gather 为开发探针路径。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** ✅ 20 前向 + 6 反向 case，err=0.0（委托原生本征精确）（[来源](../../../REPORT.md#original-report)，定位 明确含 ascend910 的 kernel 层（ascend910） 结果行）
- **Op** ✅ 拦截 5 次 · 注册=直调逐位 · dense/scale_freq 梯度 err=0.0 · sparse bwd 守卫（[来源](../../../REPORT.md#original-report)，定位 明确含 ascend910 的 op 层（ascend910） 结果行）
- **Framework** ✅ nn.Embedding+TokenMLP 消费: logits diff=0 · top1=1.0 · 续写一致率 1.0（[来源](../../../REPORT.md#original-report)，定位 明确含 ascend910 的 应用层（ascend910） 结果行）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
