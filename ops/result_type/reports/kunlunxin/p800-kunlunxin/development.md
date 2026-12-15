# result_type · p800-kunlunxin · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 torch（不注册）；P800 无 fp64，float64 黄金用例按设备能力 skip（7 pass / 0 fail / 1 skip）。

证据等级 **C0**，审阅状态 **未声明**。

- **dtype** 当前代码列bf16/fp16/fp32/fp64/int8/int32/int64/bool；历史P800明确无fp64并跳过对应黄金用例，不把代码枚举当作全部实测支持（[来源](../../../test/kernel_level.py)，定位 run(profile) 的 dtype 枚举；设备来自 profile.torch_device）
- **shape / 布局** 当前kernel定义两输入均为(2,)的类型提升矩阵；输出是dtype元数据，形状不参与数值输出；不把代码矩阵当作P800实测明细（[来源](../../../test/kernel_level.py)，定位 run(profile) 的 shape/view/stride 用例定义）
- **注册与分发** 纯 dtype 函数，不可 A1 注册（[来源](../../test-report.md#original-report)，定位 7. P800 复验 / 框架层）
- **前向 / 反向** 输出ScalarType元数据，不产生Tensor反向图，梯度不适用（[来源](../../../reference.py)，定位 文件头语义契约与 reference 函数；仅适用性说明）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
