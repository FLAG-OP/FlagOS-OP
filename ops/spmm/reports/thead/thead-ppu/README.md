# spmm · thead-ppu

<!-- profile-report:begin -->
CSR SpMM，aten::_sparse_mm 与 torch.sparse.mm 入口，对应 issue #57/#66。

- 实现路径为 index_add 组合自建（COO gather + fp32 累加）。
- 证据等级为 **C1**，审阅状态为 **未声明**。
- 发布状态为 **候选实测环境 thead-ppu-c2，尚未批准**。
- 已验证范围为 C1：PPU-ZW810E卡6（2026-11-25至27）kernel/op/framework复核通过，最小消费者基线/注入对照；依据 ops/spmm/reports/test-report.md 的“平台1: thead-ppu”范围矩阵、op层拦截证据及覆盖明细。

环境入口为 [设备 profile](../../../../../configs/devices/thead-ppu.yaml)、[环境锁](../../../../../configs/env/thead-ppu.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
