# matmul · ascend910-c2-vllm · 精度

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 分形态 dot/mv/mm/bmm 组合复用厂商 GEMM（双键注册）。

证据等级 **C2-routing-boundary**，审阅状态 **complete-pending-review**。

- **黄金** 暂无独立摘要
- **精度** 2d/fp16 max_abs=0.00000、rel=0.00000；2d/fp32 max_abs=0.00000、rel=0.00000；broadcast/fp16 max_abs=0.00000、rel=0.00000；broadcast/fp32 max_abs=0.00000、rel=0.00000。仅该组前向对原生误差，不替代黄金或梯度判据。（[来源](../../../../../probes/out/ascend910_dense_p0_probe.json)，定位 items.a1.result.matmul.*.a1_vs_native）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
