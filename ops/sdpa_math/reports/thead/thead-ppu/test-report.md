# sdpa_math · thead-ppu · 测试

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 flash/efficient 分流 O/LSE 加 exact-P 重建。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** 直测 52/52，bf16 最大误差 3.9e-3，另有尾部形状直测 47/47（[来源](../../thead-ppu.md)，定位 4. 验证 / kernel 层与 tail 直测）
- **Op** 开发栈 Op 检查 21/21，拦截 3822 次，含 6 组 gradcheck（[来源](../../thead-ppu.md)，定位 4. 验证 / test/op_level.py thead-ppu）
- **Framework** 开发栈应用层 8/8，拦截 21 次，logits 和梯度最大绝对差为 0（[来源](../../thead-ppu.md)，定位 4. 验证 / test/framework_level.py thead-ppu）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
