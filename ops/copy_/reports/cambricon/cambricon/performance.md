# copy_ · cambricon · 性能

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 A1 · Triton。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 历史基线；ops.copy_.reference=0.2357 ms（2026-09-23T04:05:27.912180+00:00）；ops.copy_.torch=0.235923 ms（2026-09-23T04:05:03.186870+00:00）；ops.copy_.triton=0.239842 ms（2026-09-23T04:04:37.787582+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/cambricon.json)，定位 cases.ops.copy_.reference, cases.ops.copy_.torch, cases.ops.copy_.triton）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
