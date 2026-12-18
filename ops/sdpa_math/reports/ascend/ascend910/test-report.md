# sdpa_math · ascend910 · 测试

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBackend（aten math，未启用 Triton/FlagGems）。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** 历史直测包含 16 种形状、3 种 dtype 及全遮蔽、哨兵、dropout、错误路径，共 52 组（[来源](../../test-report.md#original-report)，定位 明确含 ascend910 的 kernel 层 结果行）
- **Op** NPU 注册路径与原生基线误差 3.58e-7，输出与概率两类消费者的梯度均有对照（[来源](../../test-report.md#original-report)，定位 3.3 框架层 / 注册路径与原生基线、消费者梯度两行的 NPU 结果）
- **Framework** NPU mini-decoder 消费方命中 21 次，logits 最大绝对差 1.86e-8，贪心序列 8/8 步一致（[来源](../../test-report.md#original-report)，定位 3.4 应用层 / NPU（triton）列）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
