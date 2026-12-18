# dropout · p800-kunlunxin

<!-- profile-report:begin -->
验证随机 dropout 语义和统计行为。

- 实现路径为 Triton（P800 随机分支委托原生）；P800 随机分支委托原生 dropout：Triton Philox 流与 bf16 store 未通过统计/复现门禁；channels_last 布局已还原。
- 证据等级为 **C1**，审阅状态为 **未声明**。
- 发布状态为 **未列入候选包**。
- 已验证范围为 framework_level 基线/注入双跑，应用式前向消费 dropout 并对拍。

环境入口为 [设备 profile](../../../../../configs/devices/p800-kunlunxin.yaml)、[环境锁](../../../../../configs/env/p800-kunlunxin.lock.yaml)。

实现依据为 [来源](../../../PLATFORM.md#original-report)，定位 3. p800-kunlunxin 绑定 / 实现路径与绑定结论。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
