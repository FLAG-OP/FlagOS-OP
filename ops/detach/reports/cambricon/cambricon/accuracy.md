# detach · cambricon · 精度

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 A1 · torch。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** 36/36（[来源](../../test-report.md#original-report)，定位 历史 cambricon 环境及测试范围（P800 复验之前） / 黄金）
- **精度** 判定：共享存储 + requires_grad=False + shape/dtype/stride。覆盖：4 shape × 3 dtype × {requires_grad True/False} + 非连续 view。（[来源](../../test-report.md#original-report)，定位 历史 cambricon 环境及测试范围（P800 复验之前） / 3. 精度、正确性或元数据结果）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
