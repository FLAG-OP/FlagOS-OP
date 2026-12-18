# embedding · ascend910 · 精度

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 CANN index_select 行采集委托；Triton gather 为开发探针路径。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** 2026-09-30 历史黄金 350 PASS，data 本地生成；不据此推断当前候选栈通过（[来源](../../../REPORT.md#original-report)，定位 验证矩阵（历史 Ascend 与 P800 复验记录）/ 黄金（ascend910））
- **精度** 历史 kernel 20 前向与6反向 err=0，op 注册与直调逐位一致，dense/scale_freq 梯度 err=0（[来源](../../../REPORT.md#original-report)，定位 验证矩阵（历史 Ascend 与 P800 复验记录）/ kernel 层与 op 层（ascend910））

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
