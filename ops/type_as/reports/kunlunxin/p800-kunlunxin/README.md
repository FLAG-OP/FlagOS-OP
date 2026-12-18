# type_as · p800-kunlunxin

<!-- profile-report:begin -->
把 tensor 转换到另一个 tensor 的 dtype，并留在原设备。

- 实现路径为 Triton；目标 bf16 在 P800 走原生 type_as 兜底：fp16→bf16 store 实测 misaligned，fp32→bf16 有舍入偏差；其余 dtype 走 Triton。
- 证据等级为 **C1**，审阅状态为 **未声明**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 framework_level 基线/注入双跑，应用式前向消费 .type_as 并对拍。

环境入口为 [设备 profile](../../../../../configs/devices/p800-kunlunxin.yaml)、[环境锁](../../../../../configs/env/p800-kunlunxin.lock.yaml)。

实现依据为 [来源](../../../PLATFORM.md#original-report)，定位 3. p800-kunlunxin 绑定 / 实现路径与绑定结论。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
