# _local_scalar_dense · cambricon · 开发

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 A1 · torch。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 测试定义为fp32/fp16/bf16/int32/int64/bool共6 dtype；检查host值与Python类型（[来源](../../../test/kernel_level.py)，定位 run(profile) 的dtype枚举；result_type还见_DTS（测试定义，非新增实测））
- **shape / 布局** 测试定义覆盖0维与shape=(1,)单元素张量，shape=(4,)应报错；host标量输出无tensor布局（[来源](../../../test/kernel_level.py)，定位 run(profile) 的输入构造与元数据断言（测试定义，非新增实测））
- **注册与分发** `AutogradPrivateUse1`（兼容 `PrivateUse1`）（[来源](../../../PLATFORM.md#original-report)，定位 2. cambricon（MLU590）绑定 / A1 拦截 key）
- **前向 / 反向** 契约返回host标量，不建立张量反向边，梯度数值对照不适用（[来源](../../../reference.py)，定位 文件头语义契约与参考函数（契约判定，非新增实测））

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
