# spmm · ascend910 · 开发

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 index_add 组合自建（searchsorted 行展开 + fp32 累加分块; SPMM_ASCEND_CHUNK_ELEMS; 原生 SparseCsrnpu 无 addmm kernel）。

证据等级 **C1**，审阅状态 **complete-pending-review**。

- **dtype** 历史测试表列出 fp32, fp16；具体方向、布局和容差见定位章节，不外推所有输入（[来源](../../test-report.md#original-report)，定位 平台 3: ascend910（issue #74, 2026-12-08） / 精度结果）
- **shape / 布局** 训练步 CSR 16384×16384，nnz=5368709，feature=64，seed=20261201（[来源](../../gowalla_ascend_closure_20261208.json)）
- **注册与分发** AutogradPrivateUse1 和 PrivateUse1 双键。inference_mode 下 CSR 走 SparseCsrPrivateUse1，未命中本实现（[来源](../../ascend910.md)，定位 注册与 inference_mode 适用边界）
- **前向 / 反向** 同起点单次更新对照 update_ok=true，包含 dW 与梯度（[来源](../../gowalla_ascend_closure_20261208.json)）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
