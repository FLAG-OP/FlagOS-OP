# sdpa · ascend910 · 测试

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 Triton。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** 历史 Ascend kernel 36组；后续其他平台37组不在此处合并（[来源](../../accuracy.md#original-report)，定位 1.kernel层直测36组）
- **Op** 注册后计数大于 0，与直调逐位一致，原生对照输出差 1.2e-4（[来源](../../test-report.md#original-report)，定位 3. 精度结果 / 框架层 A1 注册后）
- **Framework** 历史 mini-decoder 双跑拦截 28 次，logits 差 1.95e-3，续写一致率 1.00（[来源](../../test-report.md#original-report)，定位 1. 测试范围中的应用层与 2. Ascend 环境）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
