# embedding · ascend910-c2-vllm · 开发

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 C2 引擎前向调用原生 index_select，独立于 Triton gather 探针路径。

证据等级 **C2**，审阅状态 **complete-pending-review**。

- **dtype** 真实引擎模型配置 bf16（SmolLM2-135M）；不扩展为全 dtype 算子覆盖。（[来源](../../c2_ascend910.md)，定位 开头环境表中的模型）
- **shape / 布局** 暂无独立摘要
- **注册与分发** C2 采用 PrivateUse1 推理基键；AutogradPrivateUse1 被 vllm_ascend 预先注册而发生冲突，未用该键完成本引擎试验。（[来源](../../c2_ascend910.md)，定位 第 1 节控制参数及第 4 节 dispatch key 选择）
- **前向 / 反向** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
