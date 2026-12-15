# spmm · p800-kunlunxin-gems5 · 测试

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失败, 见 ops/spmm/PLATFORM.md §2）。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** ✅ {'ok': True, 'max_err': 0.001953125, 'sentinel': 'deterministic+sensitive', 'nnz': 5330, 'latency_ms': 0.3927, 'chunking': 'chunk4096x16_vs_full_diff=0.00e+00', 'GFLOPS': 1.74}（[来源](../../test-report.md#original-report)，定位 平台 2: p800-kunlunxin-gems5（issue #66, 2026-11-30, 真机物理 XPU2） / kernel）
- **Op** ✅ 拦截 5 次; 稠密 mm 不受扰; inference_mode 边界如实记录（穿透调用抛 cusparseCreate 错）（[来源](../../../REPORT.md#original-report)，定位 p800-kunlunxin-gems5（2026-11-30, 真机物理 XPU2） / op 层）
- **Framework** ✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次（[来源](../../../REPORT.md#original-report)，定位 p800-kunlunxin-gems5（2026-11-30, 真机物理 XPU2） / 应用层）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
