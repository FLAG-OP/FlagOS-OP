# embedding · cambricon · 测试

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 原生 index_select 与 embedding_backward 委托。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** 历史前向20/20、反向6/6，err=0；3 dtype与scale_grad_by_freq 0/1，守卫2项通过（[来源](../../cambricon.md)，定位 5. 验证结果 / kernel 层）
- **Op** 历史A1拦截5次，注册与直调逐位一致，dense/scale_grad_by_freq梯度err=0，sparse前向接受、反向拒绝（[来源](../../cambricon.md)，定位 5. 验证结果 / op 层）
- **Framework** 历史 mini-decoder bf16，4 prompts×48 tokens；拦截8次、logits diff=0、greedy=1.00、embedding与首层linear梯度diff=0；报告登记FlagGems gelu启用（[来源](../../cambricon.md)，定位 5. 验证结果 / 应用层）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
