# sdpa · p800-kunlunxin

<!-- profile-report:begin -->
标准 scaled-dot-product attention 前向路径。

- 实现路径为 厂商 efficient attention 委托。
- 证据等级为 **C1**，审阅状态为 **未声明**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 framework_level 基线/注入双跑，mini-decoder 消费 + logits 容差对拍。

环境入口为 [设备 profile](../../../../../configs/devices/p800-kunlunxin.yaml)、[环境锁](../../../../../configs/env/p800-kunlunxin.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
