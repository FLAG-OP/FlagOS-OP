# embedding · ascend910

<!-- profile-report:begin -->
稠密 embedding 前向和 dense backward。

- 实现路径为 CANN index_select 行采集委托；Triton gather 为开发探针路径。
- 证据等级为 **C1**，审阅状态为 **未声明**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 framework_level 历史实验（2026-09-30）：nn.Embedding+TokenMLP 消费，logits diff=0 · top1=1.0 · 续写一致率 1.0（dev profile 范围，无 C2 声明）。

环境入口为 [设备 profile](../../../../../configs/devices/ascend910.yaml)、[环境锁](../../../../../configs/env/ascend910.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
