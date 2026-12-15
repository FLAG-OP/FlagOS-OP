# contiguous · p800-kunlunxin · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 Triton；转置路径在 P800 较慢（约 60.2 ms / 8.9 GB/s），正确性无损；后续可针对 XMLIR 重调 2D swizzle。

证据等级 **C2**，审阅状态 **未声明**。

- **性能** 历史基线；ops.contiguous.reference=0.366729 ms（2026-10-26T03:22:47.156801+00:00）；ops.contiguous.torch=0.366323 ms（2026-10-26T03:22:41.353151+00:00）；ops.contiguous.triton=59.243549 ms（2026-10-26T03:22:35.473347+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/p800-kunlunxin.json)，定位 cases.ops.contiguous.reference, cases.ops.contiguous.torch, cases.ops.contiguous.triton）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
