# type_as · p800-kunlunxin · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 Triton；目标 bf16 在 P800 走原生 type_as 兜底：fp16→bf16 store 实测 misaligned，fp32→bf16 有舍入偏差；其余 dtype 走 Triton。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** P800目标bf16走原生type_as，fp16→bf16 store曾misaligned、fp32→bf16有舍入差；其余dtype走Triton（[来源](../../test-report.md#original-report)，定位 7. P800复验（2026-10-26）结论）
- **shape / 布局** 当前测试定义(64,1024)、(1,14336)、(8,5000)、(128,5120)、(7,4097)的三dtype源/目标组合；仅说明代码范围，非独立P800逐case归档（[来源](../../../test/kernel_level.py)，定位 run(profile) 的 shape/view/stride 用例定义）
- **注册与分发** `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`）（[来源](../../../PLATFORM.md#original-report)，定位 3. p800-kunlunxin 绑定 / A1 拦截 key）
- **前向 / 反向** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
