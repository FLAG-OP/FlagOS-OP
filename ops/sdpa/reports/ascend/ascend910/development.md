# sdpa · ascend910 · 开发

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 Triton。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 历史 kernel 12 shape × fp32/fp16/bf16；仅该历史测试范围（[来源](../../accuracy.md#original-report)，定位 1.用例覆盖 / kernel层直测36组）
- **shape / 布局** 当前实现显式拒绝非方阵 causal 输入，历史直测中的普通尾块不代表该组合受支持（[来源](../../../PLATFORM.md#original-report)，定位 3c-3. 非方阵 causal 四平台现状 / ascend910）
- **注册与分发** 开发栈 A1 拦截 AutogradPrivateUse1，单独 PrivateUse1 无法覆盖该封装（[来源](../../../PLATFORM.md#original-report)，定位 2. ascend910 绑定 / 注册 key）
- **前向 / 反向** 与独立进程原生对照，dq、dk 最大差均为 4.9e-4，dv 为 3.9e-3（[来源](../../test-report.md#original-report)，定位 3. 精度结果 / 框架层 A1 注册后）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
