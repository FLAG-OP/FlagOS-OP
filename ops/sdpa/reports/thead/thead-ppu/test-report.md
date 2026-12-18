# sdpa · thead-ppu · 测试

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 flash/efficient 分流委托。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** 37/37；fp32 ≤3.6e-6 / fp16 ≤9.8e-4 / bf16 3.91e-3；哨兵通过；1k D128 ~0.12ms（[来源](../../test-report.md#original-report)，定位 2026-10-23 thead-ppu 复验 / kernel）
- **Op** ✅ AutogradCUDA 拦截 3 次、注册=直调逐位、vs 原生 0.0、梯度过；非方阵 causal 梯度 1.22e-4/1.26e-4/1.92e-3（[来源](../../../REPORT.md#original-report)，定位 thead-ppu 验证矩阵 / op）
- **Framework** mini-decoder harness 拦截 28；logits diff=0.0；top1/贪心续写一致率 1.00（非真实 vLLM）（[来源](../../test-report.md#original-report)，定位 2026-10-23 thead-ppu 复验 / 应用）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
