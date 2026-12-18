# detach · p800-kunlunxin · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 torch；共享存储的非原地视图，P800 直接复用。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 当前kernel定义bf16/fp16/fp32；仅说明代码输入范围，逐dtype实测值仍按P800原始报告（[来源](../../../test/kernel_level.py)，定位 run(profile) 的 dtype 枚举；设备来自 profile.torch_device）
- **shape / 布局** 当前kernel定义(64,1024)、(1,14336)、(8,5000)、(7,4097)；仅说明代码用例范围，P800历史复验未存逐case明细（[来源](../../../test/kernel_level.py)，定位 run(profile) 的 shape/view/stride 用例定义）
- **注册与分发** `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`）（[来源](../../../PLATFORM.md#original-report)，定位 3. p800-kunlunxin 绑定 / A1 拦截 key）
- **前向 / 反向** 契约切断梯度并共享存储；当前测试检查requires_grad=False，不把此结构检查当作反向数值测试（[来源](../../../reference.py)，定位 文件头语义契约与 reference 函数；仅适用性说明）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
