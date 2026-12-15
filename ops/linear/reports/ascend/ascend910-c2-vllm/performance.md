# linear · ascend910-c2-vllm · 性能

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 ATen 原生组合分解复用（addmm/mm; 双键 AutogradPrivateUse1+PrivateUse1）。

证据等级 **C2**，审阅状态 **complete-pending-review**。

- **性能** fp16 A1 0.1262 / native 0.1241 ms；bf16 A1 0.1267 / native 0.1242 ms；fp32 A1 0.4095 / native 0.4091 ms。历史同步局部样本，归约退化保留，不与引擎计时混算。（[来源](../../../../../probes/out/ascend910_dense_p0_probe.json)，定位 items.a1.result.linear.*.{a1_ms,native_ms}）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
