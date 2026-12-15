# embedding · ascend910-c2-vllm · 测试

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 C2 引擎前向调用原生 index_select，独立于 Triton gather 探针路径。

证据等级 **C2**，审阅状态 **complete-pending-review**。

- **Kernel** 暂无独立摘要
- **Op** 暂无独立摘要
- **Framework** EngineCore总97次，init1 + correctness48 + warmup8 + measured40，主进程0，outside_windows=0；最小单请求范围。（[来源](../../c2_ascend910.md)，定位 第 3 节调用计数与阶段归因）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
