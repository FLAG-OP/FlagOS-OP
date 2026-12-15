# native_layer_norm · ascend910-c2-vllm · 测试

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 同式组合三元组（mean/rstd fp32）+ 原生反向（双键注册）。

证据等级 **C2-routing-boundary**，审阅状态 **complete-pending-review**。

- **Kernel** 暂无独立摘要
- **Op** 暂无独立摘要
- **Framework** 2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 0 / engine总 0。生成 hits=0，仅路由边界与定向探针，不能宣称模型自然消费。维护者状态仍待审阅。（[来源](../../../../../probes/out/ascend910_dense_c2.json)，定位 runs.*.{per_op.native_layer_norm,output_match,probe_eval}）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
