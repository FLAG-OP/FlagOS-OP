# spmm · ascend910

<!-- profile-report:begin -->
CSR SpMM，aten::_sparse_mm 与 torch.sparse.mm 入口，对应 issue #57/#66。

- 实现路径为 index_add 组合自建（searchsorted 行展开 + fp32 累加分块; SPMM_ASCEND_CHUNK_ELEMS; 原生 SparseCsrnpu 无 addmm kernel）。
- 证据等级为 **C1**，审阅状态为 **PASS**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 kernel/op/framework 三层测试全绿 + 2 层 GCN consumer 基线/注入双跑（Ascend910_9382, 2026-12-08）；Gowalla 形态小型训练步闭环：同图同权重同优化器，loss/dW/梯度 rel ≤1.9e-2，step 75.2ms vs 历史 index_add 回退 693.1ms，分块峰值 646.5MB vs 不分块 2756.0MB；真实 Gowalla 训练链入口仍待台账方提供。

[源码验收记录](https://github.com/FLAG-OP/FlagOS-OP/issues/74#issuecomment-7588854014)仅适用于上述实验范围。安装验收单独记录。

环境入口为 [设备 profile](../../../../../configs/devices/ascend910.yaml)、[环境锁](../../../../../configs/env/ascend910.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
