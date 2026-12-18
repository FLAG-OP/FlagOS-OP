# embedding · p800-kunlunxin · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 原生 row-gather 与反向补偿。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** fp16 small_1k_d128：ours 0.068 ms，native 0.0358 ms；含完成守卫，非全形状提速声明（[来源](../../perf_fp16_p800-kunlunxin.json)，定位 dtype, forward.small_1k_d128 与 forward/backward 数据组）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
