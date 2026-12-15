# embedding · ascend910 · 开发

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 CANN index_select 行采集委托；Triton gather 为开发探针路径。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 已登记性能样本 float16，其他类型支持范围见独立测试（[来源](../../perf_fp16_ascend910.json)，定位 dtype 与 forward[0].dtype）
- **shape / 布局** 性能样本 num_weights=4096、num_indices=1024、dim=128；完整范围待独立登记（[来源](../../perf_fp16_ascend910.json)，定位 forward[0] / num_weights, num_indices, dim）
- **注册与分发** 2026-09-30 历史 A1 使用 AutogradPrivateUse1；PrivateUse1 的后续 C2 引擎命中属于独立 ascend910-c2-vllm 环境（[来源](../../../PLATFORM.md#original-report)，定位 2. ascend910 绑定（C2 归属 profile `ascend910-c2-vllm`，C0/C1 为历史实验） / A1 拦截 key）
- **前向 / 反向** 性能记录含前向 5 项及反向 2 项，非完整精度验收（[来源](../../perf_fp16_ascend910.json)，定位 forward 与 backward 条目数）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
