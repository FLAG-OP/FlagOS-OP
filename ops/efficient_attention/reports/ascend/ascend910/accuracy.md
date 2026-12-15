# efficient_attention · ascend910 · 精度

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_product_efficient_attention（函数直调，BHSD）+ max_seqlen/philox 契约。

证据等级 **C1**，审阅状态 **complete-pending-review**。

- **黄金** 算子历史使用说明记录 NPU 黄金校验 162/162，未据此推断其他环境覆盖（[来源](../../../README.md#original-report)，定位 script/check_accuracy.py --device npu:0 的历史记录）
- **精度** CPU fp64 参考，输出相对误差 fp16 无掩码 3.3e-4、因果 3.2e-4，bf16 3.2e-3，fp32 3.7e-7（[来源](../../accuracy.md#original-report)，定位 精度分册 / output rel 与 LSE rel）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
