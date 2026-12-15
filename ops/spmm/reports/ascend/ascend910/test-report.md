# spmm · ascend910 · 测试

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 index_add 组合自建（searchsorted 行展开 + fp32 累加分块; SPMM_ASCEND_CHUNK_ELEMS; 原生 SparseCsrnpu 无 addmm kernel）。

证据等级 **C1**，审阅状态 **complete-pending-review**。

- **Kernel** ✅ max_err 1.95e-3; 分块 diff 2.38e-7; 8192×64×64 0.48ms / 1.42 GFLOPS（[来源](../../test-report.md#original-report)，定位 平台 3: ascend910（issue #74, 2026-12-08） / kernel）
- **Op** 反向 dB 对照及计数检查通过，拦截 5 次，稠密 mm 未受影响，保留原生推理异常（[来源](../../test-report.md#original-report)，定位 平台 3 ascend910 / op）
- **Framework** 4096 节点 fp32 两层 GCN，注入 10 次，输出和传播差为 0，梯度差不超过 7.3e-12（[来源](../../test-report.md#original-report)，定位 平台 3 ascend910 / framework）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
