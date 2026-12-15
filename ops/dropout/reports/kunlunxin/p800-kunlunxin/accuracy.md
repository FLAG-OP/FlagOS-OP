# dropout · p800-kunlunxin · 精度

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 Triton（P800 随机分支委托原生）；P800 随机分支委托原生 dropout：Triton Philox 流与 bf16 store 未通过统计/复现门禁；channels_last 布局已还原。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** 189/189，0 fail（[来源](../../test-report.md#original-report)，定位 7. P800（p800-kunlunxin）复验（2026-10-26） / 黄金）
- **精度** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
