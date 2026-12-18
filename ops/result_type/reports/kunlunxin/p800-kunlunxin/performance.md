# result_type · p800-kunlunxin · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 torch（不注册）；P800 无 fp64，float64 黄金用例按设备能力 skip（7 pass / 0 fail / 1 skip）。

证据等级 **C0**，审阅状态 **未声明**。

- **性能** 历史基线；ops.result_type.reference=0.000429 ms（2026-10-26T03:25:54.006679+00:00）；ops.result_type.torch=0.000427 ms（2026-10-26T03:25:48.371279+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/p800-kunlunxin.json)，定位 cases.ops.result_type.reference, cases.ops.result_type.torch）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
