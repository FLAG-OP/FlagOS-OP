# sdpa_math · thead-ppu · 性能

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 flash/efficient 分流 O/LSE 加 exact-P 重建。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 历史基线；ops.sdpa_math.native=0.78066 ms（2026-10-24T09:27:30.888496+00:00）；ops.sdpa_math.reference=1.13581 ms（2026-10-24T09:27:31.340248+00:00）；ops.sdpa_math.thead-ppu=0.325266 ms（2026-10-24T09:27:30.530924+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/thead-ppu.json)，定位 cases.ops.sdpa_math.native, cases.ops.sdpa_math.reference, cases.ops.sdpa_math.thead-ppu）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
