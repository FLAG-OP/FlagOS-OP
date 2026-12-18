# sdpa_math · p800-kunlunxin-gems5 · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C2**，审阅状态 **未声明**。

- **性能** 共享引擎baseline22.9891秒、注入26.5759秒；联合embedding注入，非sdpa_math独立加速比（[来源](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，定位 latency_s, counts）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
