# embedding · thead-ppu-c2

<!-- profile-report:begin -->
稠密 embedding 前向和 dense backward。

- 实现路径为 原生 index_select 与 embedding_backward 委托。
- 证据等级为 **C2**，审阅状态为 **PASS**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 真实 vLLM EngineCore 双跑 2026-10-28，token 与基线一致（hits=10）。

环境入口为 [设备 profile](../../../../../configs/devices/thead-ppu-c2.yaml)、[环境锁](../../../../../configs/env/thead-ppu-c2.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
