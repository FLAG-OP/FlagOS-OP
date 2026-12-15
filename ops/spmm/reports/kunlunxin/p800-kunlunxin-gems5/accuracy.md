# spmm · p800-kunlunxin-gems5 · 精度

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失败, 见 ops/spmm/PLATFORM.md §2）。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** ✅ spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03（[来源](../../test-report.md#original-report)，定位 平台 2: p800-kunlunxin-gems5（issue #66, 2026-11-30, 真机物理 XPU2） / 黄金）
- **精度** spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03（[来源](../../../REPORT.md#original-report)，定位 p800-kunlunxin-gems5（2026-11-30, 真机物理 XPU2） / 黄金实测误差）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
