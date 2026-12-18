# embedding · p800-kunlunxin · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 原生 row-gather 与反向补偿。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 已登记性能样本 float16，其他类型支持范围见独立测试（[来源](../../perf_fp16_p800-kunlunxin.json)，定位 dtype）
- **shape / 布局** 性能样本 num_weights=4096、num_indices=1024、dim=128；完整范围待独立登记（[来源](../../perf_fp16_p800-kunlunxin.json)，定位 forward 的 small_1k_d128 用例规格）
- **注册与分发** 源码 A1 按 P800 分发到 AutogradCUDA，历史注册路径 hooked=direct 逐位（[来源](../../../REPORT.md#original-report)，定位 验证矩阵（三层，P800）与 A1 注册点）
- **前向 / 反向** 性能记录含前向 5 项及反向 2 项，非完整精度验收（[来源](../../perf_fp16_p800-kunlunxin.json)，定位 backward 的2个样本与 forward 的5个样本）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
