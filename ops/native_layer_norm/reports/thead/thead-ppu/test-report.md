# native_layer_norm · thead-ppu · 测试

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 native 委托（native_layer_norm_backward 反向）。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** 三 dtype 直调及哨兵通过，max_err=0.001953125（[来源](../../test-report.md#original-report)，定位 2026-11-25/26 卡6真武部分 / 范围矩阵 / kernel）
- **Op** 注册/精度/反向与回退验证通过；op层拦截4次，inference_mode命中0（[来源](../../test-report.md#original-report)，定位 2026-11-25/26 卡6真武部分 / 范围矩阵与op层拦截证据）
- **Framework** bf16 pre-LN block（LN+Linear+GELU+Linear）基线/注入 logits_diff=0，greedy_match=True（[来源](../../test-report.md#original-report)，定位 2026-11-25/26 卡6真武部分 / 范围矩阵 / framework）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
