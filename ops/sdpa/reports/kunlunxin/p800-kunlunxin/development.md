# sdpa · p800-kunlunxin · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 厂商 efficient attention 委托。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 历史测试表列出 fp32, bf16；具体方向、布局和容差见定位章节，不外推所有输入（[来源](../../test-report.md#original-report)，定位 2026-09-22 p800-kunlunxin 复验 / 精度结果）
- **shape / 布局** 当前实现拒绝非方阵 causal，历史复验不据此扩展至该输入（[来源](../../../PLATFORM.md#original-report)，定位 3c-3. 非方阵 causal 四平台现状 / p800-kunlunxin）
- **注册与分发** A1 注册 AutogradCUDA，历史检查已拦截，注册输出与直调一致（[来源](../../test-report.md#original-report)，定位 2026-09-22 p800-kunlunxin 复验 / A1 op）
- **前向 / 反向** 直调 q/k/v 与可微掩码反向通过，dq、dk、dv 完成梯度对照（[来源](../../test-report.md#original-report)，定位 2026-09-22 p800-kunlunxin 复验 / A1 op）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
