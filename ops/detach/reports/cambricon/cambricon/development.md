# detach · cambricon · 开发

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 A1 · torch。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 测试定义包含bf16/fp16/fp32；具体布局、方向和断言以run(profile)为准（[来源](../../../test/kernel_level.py)，定位 run(profile) 的dtype枚举；result_type还见_DTS（测试定义，非新增实测））
- **shape / 布局** 历史报告覆盖4种shape×3 dtype×requires_grad True/False与非连续view，要求共享存储并保留shape/dtype/stride（[来源](../../test-report.md#original-report)，定位 2026-09-18寒武纪历史记录 / 3. 精度、正确性或元数据结果（P800复验之前））
- **注册与分发** `AutogradPrivateUse1`（兼容 `PrivateUse1`）（[来源](../../../PLATFORM.md#original-report)，定位 2. cambricon（MLU590）绑定 / A1 拦截 key）
- **前向 / 反向** 契约主动断开autograd；历史报告检查requires_grad=False、共享存储，反向传播不属于该返回值语义（[来源](../../../reference.py)，定位 文件头语义契约与参考函数（契约判定，非新增实测））

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
