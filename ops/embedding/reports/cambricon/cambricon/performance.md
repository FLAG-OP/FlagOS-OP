# embedding · cambricon · 性能

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 原生 index_select 与 embedding_backward 委托。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** fp16 small_1k_d128：ours 0.0681 ms，native 0.0445 ms；含完成守卫，非全形状提速声明（[来源](../../perf_fp16_cambricon.json)，定位 forward[0] / ours_ms, native_ms, shape）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
