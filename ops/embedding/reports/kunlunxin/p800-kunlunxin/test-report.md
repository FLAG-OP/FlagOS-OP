# embedding · p800-kunlunxin · 测试

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 原生 row-gather 与反向补偿。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** 历史 P800 前向20/20，FP32/FP16/BF16 误差0；反向6/6，重复索引、padding、频率缩放误差0（[来源](../../../REPORT.md#original-report)，定位 验证矩阵（三层，P800））
- **Op** A1 拦截5次；hooked=direct 逐位，dense/scale/sparse边界通过（[来源](../../../REPORT.md#original-report)，定位 验证矩阵（三层，P800） / A1 op）
- **Framework** FlagGems enabled 下 nn.Embedding+MLP，logits和梯度差0，贪心一致率1.00（[来源](../../../REPORT.md#original-report)，定位 验证矩阵（三层，P800） / 应用层）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
