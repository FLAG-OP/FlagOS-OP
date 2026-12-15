# sdpa_math · ascend910 · 性能

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBackend（aten math，未启用 Triton/FlagGems）。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 历史基线；ops.sdpa_math.reference=0.891694 ms（2026-09-30T06:54:03.649727+00:00）；ops.sdpa_math.torch=0.568965 ms（2026-09-30T06:53:49.812702+00:00）；ops.sdpa_math.triton=0.503851 ms（2026-09-30T06:53:35.450655+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/ascend910.json)，定位 cases.ops.sdpa_math.reference, cases.ops.sdpa_math.torch, cases.ops.sdpa_math.triton）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
