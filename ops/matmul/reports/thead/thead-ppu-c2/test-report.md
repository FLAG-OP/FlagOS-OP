# matmul · thead-ppu-c2 · 测试

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 native 委托（分形态组合反向）。

证据等级 **C2-routing-boundary**，审阅状态 **PASS**。

- **Kernel** 暂无独立摘要
- **Op** 暂无独立摘要
- **Framework** 两模型的 worker 和生成阶段均为零命中，独立定向探针逐位相等（[来源](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 models.*.generation_window_hits, models.*.engine_worker_hits, engine_probe.bitwise_match.matmul）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
