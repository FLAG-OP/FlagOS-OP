# type_as · cambricon · 开发

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 A1 · Triton。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 历史测试表列出 float32, float16, bfloat16；具体方向、布局和容差见定位章节，不外推所有输入（[来源](../../test-report.md#original-report)，定位 历史 cambricon 环境及测试范围（P800 复验之前） / 精度结果）
- **shape / 布局** 历史报告覆盖14336/5000/5120/4097非整倍数维及转置、permute、步长、expand、channels_last，stride与原生一致（[来源](../../test-report.md#original-report)，定位 2026-09-18寒武纪历史记录 / 3. 精度、正确性或元数据结果（P800复验之前））
- **注册与分发** `AutogradPrivateUse1`（兼容 `PrivateUse1`）（[来源](../../../PLATFORM.md#original-report)，定位 2. cambricon（MLU590）绑定 / A1 拦截 key）
- **前向 / 反向** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
