# copy_ · p800-kunlunxin · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 Triton；dst=bf16 且 src 非 bf16 时先用原生 type_as 转换；P800 原生 copy_ 广播路径实测错值，reference 已物化广播源后判卷。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** P800复验记录dst=bf16且src非bf16时先用原生type_as；当前测试三dtype源/目标组合不等于逐case实测原件（[来源](../../test-report.md#original-report)，定位 7. P800复验（2026-10-26）结论与kernel测试dts定义）
- **shape / 布局** 当前测试定义(64,1024)、(1,14336)、(8,5000)、(7,4097)与广播；P800原生广播错值，历史复验使用物化广播源的reference（[来源](../../../test/kernel_level.py)，定位 run(profile) 的 shape/view/stride 用例定义）
- **注册与分发** `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`）（[来源](../../../PLATFORM.md#original-report)，定位 3. p800-kunlunxin 绑定 / A1 拦截 key）
- **前向 / 反向** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
