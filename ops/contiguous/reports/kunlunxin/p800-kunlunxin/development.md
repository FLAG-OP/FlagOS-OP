# contiguous · p800-kunlunxin · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 Triton；转置路径在 P800 较慢（约 60.2 ms / 8.9 GB/s），正确性无损；后续可针对 XMLIR 重调 2D swizzle。

证据等级 **C2**，审阅状态 **未声明**。

- **dtype** 当前kernel定义bf16/fp16/fp32；仅说明代码输入范围，逐dtype实测值仍按P800原始报告（[来源](../../../test/kernel_level.py)，定位 run(profile) 的 dtype 枚举；设备来自 profile.torch_device）
- **shape / 布局** 当前测试含转置(1,14336)、(8,5000)、(128,5120)、(7,4097)及非dense视图；P800历史表仅记PASS（[来源](../../../test/kernel_level.py)，定位 run(profile) 的 shape/view/stride 用例定义）
- **注册与分发** `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`）（[来源](../../../PLATFORM.md#original-report)，定位 3. p800-kunlunxin 绑定 / A1 拦截 key）
- **前向 / 反向** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
