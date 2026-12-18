# sdpa · mlu590 · 测试

<!-- profile-report:begin -->
适用范围为 `mlu590`，实现方式为 TMO / fused overrideable 委托。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** 37/37；fp32 1.79e-7 / fp16 4.88e-4 / bf16 3.91e-3；哨兵通过；1k D128 0.25ms（[来源](../../test-report.md#original-report)，定位 2026-09-23 mlu590 复验 / kernel）
- **Op** ✅ AutogradPrivateUse1 拦截、注册=直调(逐位)、vs 原生 4.88e-4、梯度通过（[来源](../../../REPORT.md#original-report)，定位 mlu590 验证矩阵 / op）
- **Framework** mini-decoder harness 拦截 28；logits 1.95e-3；贪心续写一致率 1.00（非真实 vLLM）（[来源](../../test-report.md#original-report)，定位 2026-09-23 mlu590 复验 / 应用）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
