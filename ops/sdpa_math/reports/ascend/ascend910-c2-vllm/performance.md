# sdpa_math · ascend910-c2-vllm · 性能

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBackend（aten math，未启用 Triton/FlagGems）。

证据等级 **C2**，审阅状态 **complete-pending-review**。

- **性能** 同MATH路径inject/baseline_math中位比1.0634；相对原生融合注意力inject/baseline=1.2876。warmup1+repeats5，均为模型墙钟，不能作为算子加速比。（[来源](../../c2_ascend910.md)，定位 第 6 节性能门禁及I/O干扰）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
