# spmm · p800-kunlunxin-gems5

<!-- profile-report:begin -->
CSR SpMM，aten::_sparse_mm 与 torch.sparse.mm 入口，对应 issue #57/#66。

- 实现路径为 index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失败, 见 ops/spmm/PLATFORM.md §2）。
- 证据等级为 **C1**，审阅状态为 **未声明**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 kernel/op/framework 三层测试全绿 + framework_level 2 层 GCN consumer 基线/注入双跑（真机物理 XPU2, 2026-11-30, 前置取证 probes/p800_dense_sparse_probe.json）。训练验收以 Gowalla 形态 replica 精度/性能为准（平台决定 2026-12-01：loss 轨迹跨进程逐位一致 + 步时/峰值/分块收益存档, 见 reports/test-report.md；真实 FlagScale+Torch-FL 链路为后续可选加强项）。

环境入口为 [设备 profile](../../../../../configs/devices/p800-kunlunxin-gems5.yaml)、[环境锁](../../../../../configs/env/p800-kunlunxin-gems5.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
