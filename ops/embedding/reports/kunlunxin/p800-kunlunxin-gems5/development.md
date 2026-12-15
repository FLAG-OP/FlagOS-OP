# embedding · p800-kunlunxin-gems5 · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 原生 row-gather 与反向补偿。

证据等级 **C2**，审阅状态 **未声明**。

- **dtype** 本栈复测FP32/FP16/BF16前向20项、反向6项误差0（[来源](../../../../../docs/flaggems5-p800-retest.md)，定位 第1节生产路径、第2.1节三层测试及2.2节黄金精度的5.0结果）
- **shape / 布局** 暂无独立摘要
- **注册与分发** 本栈A1 aten拦截AutogradCUDA+厂商index_select委托（[来源](../../../../../docs/flaggems5-p800-retest.md)，定位 第1节生产路径、第2.1节三层测试及2.2节黄金精度的5.0结果）
- **前向 / 反向** 本栈6反向，dense/scale_freq梯度差0（[来源](../../../../../docs/flaggems5-p800-retest.md)，定位 第1节生产路径、第2.1节三层测试及2.2节黄金精度的5.0结果）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
