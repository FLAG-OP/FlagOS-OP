# efficient_attention · ascend910 · 开发

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_product_efficient_attention（函数直调，BHSD）+ max_seqlen/philox 契约。

证据等级 **C1**，审阅状态 **complete-pending-review**。

- **dtype** 历史注册探针覆盖 fp16、bf16、fp32，含 causal 用例（[来源](../../test-report.md#original-report)，定位 测试报告 / 探针 a1_registered）
- **shape / 布局** 稠密 BSHD 入口。历史测例明确检查 packed、window 和非等长反向等拒绝边界（[来源](../../test-report.md#original-report)，定位 测试报告 / kernel 边界拒绝）
- **注册与分发** AutogradPrivateUse1 与 PrivateUse1 双键，验证 grad、no_grad 和 inference_mode 三种模式（[来源](../../../README.md#original-report)，定位 算子交付说明中的双键注册及三层入口）
- **前向 / 反向** 与 fp64 参考比较 dq、dk、dv，fp16 误差在 1e-2 档、fp32 在 1e-5 档，bf16 反向表格未列数值（[来源](../../accuracy.md#original-report)，定位 精度分册 / 反向 dq/dk/dv）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
