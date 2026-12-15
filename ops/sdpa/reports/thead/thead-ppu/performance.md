# sdpa · thead-ppu · 性能

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 flash/efficient 分流委托。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 历史基线；ops.sdpa.native.forward=0.104098 ms（2026-10-24T09:27:28.947533+00:00）；ops.sdpa.thead-ppu.forward=0.113115 ms（2026-10-24T09:27:28.252568+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/thead-ppu.json)，定位 cases.ops.sdpa.native.forward, cases.ops.sdpa.thead-ppu.forward）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
