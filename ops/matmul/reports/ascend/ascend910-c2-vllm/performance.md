# matmul · ascend910-c2-vllm · 性能

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 分形态 dot/mv/mm/bmm 组合复用厂商 GEMM（双键注册）。

证据等级 **C2-routing-boundary**，审阅状态 **complete-pending-review**。

- **性能** 2d/fp16 A1 0.0658 / native 0.0653 ms；2d/fp32 A1 0.2109 / native 0.2101 ms；broadcast/fp16 A1 0.0816 / native 0.0249 ms；broadcast/fp32 A1 0.0819 / native 0.0658 ms。历史同步局部样本，归约退化保留，不与引擎计时混算。（[来源](../../../../../probes/out/ascend910_dense_p0_probe.json)，定位 items.a1.result.matmul.*.{a1_ms,native_ms}）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
