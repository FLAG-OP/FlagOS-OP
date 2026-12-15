# sdpa · thead-ppu · 精度

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 flash/efficient 分流委托。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** 397/397；worst 7.812e-3（bf16 float-mask，容差内）；extreme fp32 rel 4.988e-3（[来源](../../test-report.md#original-report)，定位 2026-10-23 thead-ppu 复验 / 黄金）
- **精度** ✅ 397/397，worst 7.81e-3（bf16 float-mask，容差内）（[来源](../../../REPORT.md#original-report)，定位 thead-ppu 验证矩阵 / 黄金实测误差）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
