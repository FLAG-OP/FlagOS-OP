# empty_strided · cambricon · 开发

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 A1 · torch。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 测试定义包含bf16/fp16/fp32；具体布局、方向和断言以run(profile)为准（[来源](../../../test/kernel_level.py)，定位 run(profile) 的dtype枚举；result_type还见_DTS（测试定义，非新增实测））
- **shape / 布局** 契约按size/stride分配未初始化张量；测试定义含(4,4) stride=[1,0]重叠与(0,5)零元素（[来源](../../../test/kernel_level.py)，定位 run(profile) 的输入构造与元数据断言（测试定义，非新增实测））
- **注册与分发** `AutogradPrivateUse1`（兼容 `PrivateUse1`）（[来源](../../../PLATFORM.md#original-report)，定位 2. cambricon（MLU590）绑定 / A1 拦截 key）
- **前向 / 反向** 按size/stride分配契约，无输入张量数值依赖；该入口无数值反向对照（[来源](../../../reference.py)，定位 文件头语义契约与参考函数（契约判定，非新增实测））

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
