# result_type · p800-kunlunxin

<!-- profile-report:begin -->
计算两个输入的 PyTorch dtype 提升结果。

- 实现路径为 torch（不注册）；P800 无 fp64，float64 黄金用例按设备能力 skip（7 pass / 0 fail / 1 skip）。
- 证据等级为 **C0**，审阅状态为 **未声明**。
- 发布状态为 **未列入候选包**。
- 已验证范围为 仅契约/直调范围——framework 脚本只跑原生 torch 前向，未消费仓库目标实现、无基线/实现对拍（output_match 固定返回），按 docs/testing.md 停在 C0。

环境入口为 [设备 profile](../../../../../configs/devices/p800-kunlunxin.yaml)、[环境锁](../../../../../configs/env/p800-kunlunxin.lock.yaml)。

实现依据为 [来源](../../../PLATFORM.md#original-report)，定位 3. p800-kunlunxin 绑定 / 实现路径与绑定结论。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
