# sdpa_math · thead-ppu · 开发

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 flash/efficient 分流 O/LSE 加 exact-P 重建。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** fp32 / fp16 / bf16；按本 profile 实现选择原生或组合回退，边界见三方对照与52组直测（[来源](../../test-report.md#original-report)，定位 1. 测试范围中明确包含 thead-ppu 的 kernel 52组及3.1、3.2）
- **shape / 布局** 尾部直测覆盖 3072、5000、5120、5000×5001 及长度 4096 的浮点掩码（[来源](../../thead-ppu.md)，定位 4. 验证 / tail 直测）
- **注册与分发** 历史首测 AutogradCUDA 命中 6/7，inference_mode 未命中，单 CUDA 键命中 7/7 但有反向警告（[来源](../../thead-ppu.md)，定位 2. 环境与首测 / 注册 key）
- **前向 / 反向** Op 层含 6 组梯度检查，应用层梯度最大绝对差为 0（[来源](../../thead-ppu.md)，定位 4. 验证 / 框架层与应用层）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
