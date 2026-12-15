# efficient_attention · ascend910 · 性能

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_product_efficient_attention（函数直调，BHSD）+ max_seqlen/philox 契约。

证据等级 **C1**，审阅状态 **complete-pending-review**。

- **性能** 历史基线；ops.efficient_attention.a1=0.29437 ms（2026-12-10T06:31:31.649752+00:00）；各 case 的环境指纹独立，不作为当前实现统一加速比（[来源](../../../../../perf/baselines/ascend910.json)，定位 cases.ops.efficient_attention.a1）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
