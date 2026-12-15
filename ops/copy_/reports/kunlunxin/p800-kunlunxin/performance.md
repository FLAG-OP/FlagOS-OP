# copy_ · p800-kunlunxin · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 Triton；dst=bf16 且 src 非 bf16 时先用原生 type_as 转换；P800 原生 copy_ 广播路径实测错值，reference 已物化广播源后判卷。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 历史基线；ops.copy_.reference=0.244589 ms（2026-10-26T03:23:10.693742+00:00）；ops.copy_.torch=0.365425 ms（2026-10-26T03:23:04.994997+00:00）；ops.copy_.triton=0.481621 ms（2026-10-26T03:22:59.177196+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/p800-kunlunxin.json)，定位 cases.ops.copy_.reference, cases.ops.copy_.torch, cases.ops.copy_.triton）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
