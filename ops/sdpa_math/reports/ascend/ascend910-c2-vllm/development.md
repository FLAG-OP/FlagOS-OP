# sdpa_math · ascend910-c2-vllm · 开发

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBackend（aten math，未启用 Triton/FlagGems）。

证据等级 **C2**，审阅状态 **complete-pending-review**。

- **dtype** 模型配置 bf16；另有主进程 fp16 math 探针，探针不能替代模型消费。（[来源](../../c2_ascend910.md)，定位 环境表及第 3 节主进程 probe）
- **shape / 布局** 暂无独立摘要
- **注册与分发** FLAGOS_SDPA_MATH_ATTN=1 指定引擎 attention 补丁，inject显式FLAGOS_A1_IMPL=torch；FlagGems与Triton未用于该引擎路径。（[来源](../../c2_ascend910.md)，定位 第 1 节环境控制及第 7 节版本指纹）
- **前向 / 反向** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
