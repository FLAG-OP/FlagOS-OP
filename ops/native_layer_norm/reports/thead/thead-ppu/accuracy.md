# native_layer_norm · thead-ppu · 精度

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 native 委托（native_layer_norm_backward 反向）。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** 24/24 PASS，报告 worst=4.883e-4（[来源](../../accuracy.md#original-report)，定位 黄金校验（真机cuda:6），仅thead-ppu部分）
- **精度** 24/24 PASS，报告 worst=4.883e-4；黄金实测记录，容差规则见精度分册，未将阈值作为误差（[来源](../../accuracy.md#original-report)，定位 黄金校验（真机cuda:6）与容差依据）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
