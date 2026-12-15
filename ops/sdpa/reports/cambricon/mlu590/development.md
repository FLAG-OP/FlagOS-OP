# sdpa · mlu590 · 开发

<!-- profile-report:begin -->
适用范围为 `mlu590`，实现方式为 TMO / fused overrideable 委托。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 历史测试表列出 fp32, fp16, bf16；具体方向、布局和容差见定位章节，不外推所有输入（[来源](../../test-report.md#original-report)，定位 2026-09-23 mlu590 复验 / 精度结果）
- **shape / 布局** 当前实现拒绝非方阵 causal，未把其他设备的非方阵测例计入本环境（[来源](../../../PLATFORM.md#original-report)，定位 3c-3. 非方阵 causal 四平台现状 / mlu590）
- **注册与分发** A1 注册 AutogradPrivateUse1，拦截后输出与直调逐位一致（[来源](../../test-report.md#original-report)，定位 2026-09-23 mlu590 复验 / A1 op）
- **前向 / 反向** 历史 A1 梯度误差不超过 6.1e-5（[来源](../../test-report.md#original-report)，定位 2026-09-23 mlu590 复验 / A1 op）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
