# matmul · ascend910-c2-vllm · 开发

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 分形态 dot/mv/mm/bmm 组合复用厂商 GEMM（双键注册）。

证据等级 **C2-routing-boundary**，审阅状态 **complete-pending-review**。

- **dtype** A1 对原生实测样本 2d/fp16、2d/fp32、broadcast/fp16、broadcast/fp32；覆盖范围限原件列出的配置。（[来源](../../../../../probes/out/ascend910_dense_p0_probe.json)，定位 items.a1.result.matmul）
- **shape / 布局** 暂无独立摘要
- **注册与分发** AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode 经基键，linear 代表性分发探针与引擎注册清单互证。（[来源](../../../../../probes/ascend910_dense_p0_report.md)，定位 第 4 节分发 key 口径及第 7 节真实引擎注册）
- **前向 / 反向** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
