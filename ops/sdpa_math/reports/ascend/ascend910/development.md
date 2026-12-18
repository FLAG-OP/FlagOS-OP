# sdpa_math · ascend910 · 开发

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBackend（aten math，未启用 Triton/FlagGems）。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** fp32 / fp16 / bf16；按本 profile 实现选择原生或组合回退，边界见三方对照与52组直测（[来源](../../test-report.md#original-report)，定位 1. 测试范围中明确包含 ascend910 的 kernel 52组及3.1、3.2）
- **shape / 布局** NPU 直测覆盖 16 种形状，每种 3 个 dtype，另测全遮蔽、哨兵、dropout 和错误路径（[来源](../../test-report.md#original-report)，定位 1. 测试范围与 3.2 kernel 层直测 / NPU 列）
- **注册与分发** 开发栈 A1 拦截键为 AutogradPrivateUse1，真实引擎的验证另归独立环境（[来源](../../../PLATFORM.md#original-report)，定位 2. ascend910 绑定 / A1 拦截 key）
- **前向 / 反向** NPU 输出与概率消费者的梯度误差分别为 4.3e-7 和 7.5e-8（[来源](../../test-report.md#original-report)，定位 3.3 框架层 / out-消费者和 P-消费者与参考反传对比）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
