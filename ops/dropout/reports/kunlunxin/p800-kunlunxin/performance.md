# dropout · p800-kunlunxin · 性能

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 Triton（P800 随机分支委托原生）；P800 随机分支委托原生 dropout：Triton Philox 流与 bf16 store 未通过统计/复现门禁；channels_last 布局已还原。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** 历史基线；ops.dropout.reference=0.384936 ms（2026-10-26T03:24:08.742858+00:00）；ops.dropout.torch=0.384984 ms（2026-10-26T03:24:02.834241+00:00）；ops.dropout.triton=0.385008 ms（2026-10-26T03:23:57.032295+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/p800-kunlunxin.json)，定位 cases.ops.dropout.reference, cases.ops.dropout.torch, cases.ops.dropout.triton）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
