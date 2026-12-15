# sdpa_math · p800-kunlunxin

<!-- profile-report:begin -->
私有 SDPA math 后端，同时返回完整概率图。

- 实现路径为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。
- 证据等级为 **C1**，审阅状态为 **未声明**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 framework_level 基线/注入双跑，mini-decoder 消费 + 输出对拍。

环境入口为 [设备 profile](../../../../../configs/devices/p800-kunlunxin.yaml)、[环境锁](../../../../../configs/env/p800-kunlunxin.lock.yaml)。

实现依据为 [来源](../../test-report.md#original-report)，定位 2026-10-01 P800 复验 / p800_fast_level direct 与 fused backward。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
