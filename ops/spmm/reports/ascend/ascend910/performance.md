# spmm · ascend910 · 性能

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 index_add 组合自建（searchsorted 行展开 + fp32 累加分块; SPMM_ASCEND_CHUNK_ELEMS; 原生 SparseCsrnpu 无 addmm kernel）。

证据等级 **C1**，审阅状态 **complete-pending-review**。

- **性能** 10 个计时步均值 75.165 ms 对照 693.101 ms；注入峰值 646.53 MB，对照为 CSR index_add，非厂商原生（[来源](../../gowalla_ascend_closure_20261208.json)）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
