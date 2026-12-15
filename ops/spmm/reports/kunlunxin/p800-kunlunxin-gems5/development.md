# spmm · p800-kunlunxin-gems5 · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失败, 见 ops/spmm/PLATFORM.md §2）。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 历史测试表列出 fp32, fp16；具体方向、布局和容差见定位章节，不外推所有输入（[来源](../../test-report.md#original-report)，定位 平台 2: p800-kunlunxin-gems5（issue #66, 2026-11-30, 真机物理 XPU2） / 精度结果）
- **shape / 布局** 台账N64/512、非整倍数K、小N和空行/重复列/无序索引；训练replica16384节点×64维，nnz1074350，2块（[来源](../../test-report.md#original-report)，定位 平台2范围矩阵与Gowalla形态训练步replica）
- **注册与分发** aten::_sparse_mm@AutogradCUDA 拦截5次；稠密mm不受扰；inference_mode零命中并抛原生cusparseCreate错误（[来源](../../test-report.md#original-report)，定位 op层拦截证据（profile p800-kunlunxin-gems5））
- **前向 / 反向** kernel覆盖d_vals/dB，Op层dB对拍；4k节点2层GCN两级梯度差[0,0]（[来源](../../test-report.md#original-report)，定位 平台2范围矩阵）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
