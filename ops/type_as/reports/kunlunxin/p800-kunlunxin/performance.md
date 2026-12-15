# type_as · p800-kunlunxin · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 Triton；目标 bf16 在 P800 走原生 type_as 兜底：fp16→bf16 store 实测 misaligned，fp32→bf16 有舍入偏差；其余 dtype 走 Triton。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 历史基线；ops.type_as.reference=0.21327 ms（2026-10-26T03:26:17.529304+00:00）；ops.type_as.torch=0.213131 ms（2026-10-26T03:26:11.727619+00:00）；ops.type_as.triton=0.516311 ms（2026-10-26T03:26:05.989127+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/p800-kunlunxin.json)，定位 cases.ops.type_as.reference, cases.ops.type_as.torch, cases.ops.type_as.triton）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
