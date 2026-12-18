# sdpa · thead-ppu · 开发

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 flash/efficient 分流委托。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 历史测试表列出 fp32, fp16, bf16；具体方向、布局和容差见定位章节，不外推所有输入（[来源](../../test-report.md#original-report)，定位 2026-10-23 thead-ppu 复验 / 精度结果）
- **shape / 布局** 非方阵 causal 的无掩码和带掩码路径均走 efficient，包含 GQA 和非对齐 bias（[来源](../../../PLATFORM.md#original-report)，定位 3c-3. 非方阵 causal 四平台现状 / thead-ppu）
- **注册与分发** 历史本地 A1 用 AutogradCUDA，探针命中 6/7，inference_mode 未命中（[来源](../../test-report.md#original-report)，定位 2026-10-23 thead-ppu 复验 / A1 op）
- **前向 / 反向** 非方阵 causal 对 CPU 参考的梯度差 dq 1.22e-4、dk 1.26e-4、dv 1.92e-3（[来源](../../test-report.md#original-report)，定位 2026-10-25 thead-ppu 非方阵 causal 复验 / A1 op）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
