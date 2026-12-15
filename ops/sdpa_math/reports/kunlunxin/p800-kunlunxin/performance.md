# sdpa_math · p800-kunlunxin · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 历史基线；ops.sdpa_math.native=1.03468 ms（2026-10-01T13:19:04.750914+00:00）；ops.sdpa_math.p800=0.484812 ms（2026-10-01T13:18:55.320243+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/p800-kunlunxin.json)，定位 cases.ops.sdpa_math.native, cases.ops.sdpa_math.p800）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
