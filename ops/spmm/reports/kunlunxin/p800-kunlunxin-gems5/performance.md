# spmm · p800-kunlunxin-gems5 · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失败, 见 ops/spmm/PLATFORM.md §2）。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 2026-12-01报告记录replica步时134.3/137.9/137.6ms（基线/2块/不分块），峰值827.7/812.7/831.6MiB；原始JSON profile与报告不一致需复核（[来源](../../test-report.md#original-report)，定位 Gowalla形态训练步replica / 指标表）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
