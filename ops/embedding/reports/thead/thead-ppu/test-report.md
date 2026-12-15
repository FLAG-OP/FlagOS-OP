# embedding · thead-ppu · 测试

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 原生 index_select 与 embedding_backward 委托。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** ✅ 6/6，max_backward_err=0.0（3 dtype × scale 0/1，原生直通）（[来源](../../test-report.md#original-report)，定位 7. thead-ppu（PPU ZW810E）复跑结果 / kernel backward）
- **Op** A1 拦截 5 次，注册与直调逐位一致，dense 和频率缩放梯度差为 0，接受稀疏前向并拒绝稀疏反向（[来源](../../test-report.md#original-report)，定位 7. thead-ppu 复跑结果 / A1 op）
- **Framework** ✅ 拦截 8 次；logits diff=0.000e+00；greedy 1.00；两级梯度 diff=0（flag_gems 缺证, 纯 A1 拦截口径）（[来源](../../test-report.md#original-report)，定位 7. thead-ppu（PPU ZW810E）复跑结果 / 应用层）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
