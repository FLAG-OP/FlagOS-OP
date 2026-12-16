# native_layer_norm · thead-ppu

<!-- profile-report:begin -->
aten::native_layer_norm 原语（台账 13,593 次; 与 layer_norm 配对验证）。

- 实现路径为 native 委托（native_layer_norm_backward 反向）。
- 证据等级为 **C1**，审阅状态为 **未声明**。
- 发布状态为 **安装候选 thead-ppu-c2 的补充证据**。
- 已验证范围为 C1：PPU-ZW810E卡6（2026-11-25至27）kernel/op/framework复核通过，最小消费者基线/注入对照；依据 ops/native_layer_norm/reports/test-report.md 的真武范围矩阵、op层拦截证据及覆盖明细。

环境入口为 [设备 profile](../../../../../configs/devices/thead-ppu.yaml)、[环境锁](../../../../../configs/env/thead-ppu.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
