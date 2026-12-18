# native_layer_norm · p800-kunlunxin-gems5

<!-- profile-report:begin -->
aten::native_layer_norm 原语（台账 13,593 次; 与 layer_norm 配对验证）。

- 实现路径为 P800 native 委托与组合实现。
- 证据等级为 **C1**，审阅状态为 **PASS**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 PR #68 已验收的 P800 六入口小模型样例。历史脚本 profile p800-kunlunxin 对应 FlagGems 5.0.0 环境。安装候选另在 #88 验证。

[源码验收记录](https://github.com/FLAG-OP/FlagOS-OP/pull/68)仅适用于上述实验范围。安装验收单独记录。

环境入口为 [设备 profile](../../../../../configs/devices/p800-kunlunxin-gems5.yaml)、[环境锁](../../../../../configs/env/p800-kunlunxin-gems5.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
