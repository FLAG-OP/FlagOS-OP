# _local_scalar_dense · p800-kunlunxin · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 torch；item 底层私有原语，P800 直接复用。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 历史基线；ops._local_scalar_dense.reference=0.0146 ms（2026-10-26T03:25:36.917559+00:00）；ops._local_scalar_dense.torch=0.016203 ms（2026-10-26T03:25:31.157959+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/p800-kunlunxin.json)，定位 cases.ops._local_scalar_dense.reference, cases.ops._local_scalar_dense.torch）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
