# result_type · cambricon · 开发

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 experimental · torch。

证据等级 **C0**，审阅状态 **未声明**。

- **dtype** 测试定义为bf16/fp16/fp32/fp64/int8/int32/int64/bool共8 dtype的64对提升矩阵（[来源](../../../test/kernel_level.py)，定位 run(profile) 的dtype枚举；result_type还见_DTS（测试定义，非新增实测））
- **shape / 布局** 契约只返回公共dtype；测试定义为两输入shape=(2,)的8×8类型提升矩阵，不据此外推所有标量重载（[来源](../../../test/kernel_level.py)，定位 run(profile) 的输入构造与元数据断言（测试定义，非新增实测））
- **注册与分发** 纯 dtype 函数，不可 A1 注册（[来源](../../test-report.md#original-report)，定位 1. 测试范围 / 框架层与注册契约）
- **前向 / 反向** 纯dtype元数据契约，无数值tensor输出与梯度，反向数值测试不适用（[来源](../../../reference.py)，定位 文件头语义契约与参考函数（契约判定，非新增实测））

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
