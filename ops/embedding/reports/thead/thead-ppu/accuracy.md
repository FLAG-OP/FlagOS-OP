# embedding · thead-ppu · 精度

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 原生 index_select 与 embedding_backward 委托。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** ✅ 174/174，worst=0.000e+00（--impl thead-ppu，逐位判据）（[来源](../../test-report.md#original-report)，定位 7. thead-ppu（PPU ZW810E）复跑结果 / 黄金）
- **精度** 174/174，worst=0（逐位）（[来源](../../../REPORT.md#original-report)，定位 验证矩阵（三层，thead-ppu / PPU ZW810E） / 黄金实测误差）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
