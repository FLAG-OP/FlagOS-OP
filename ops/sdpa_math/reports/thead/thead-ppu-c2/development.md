# sdpa_math · thead-ppu-c2 · 开发

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 历史 C2 使用 torch_level ATen 组合（SDPA_MATH_IMPL=torch）；dev fast 路径独立记录。

证据等级 **C2**，审阅状态 **PASS**。

- **dtype** 暂无独立摘要
- **shape / 布局** 暂无独立摘要
- **注册与分发** 历史 C2 使用 CUDA 成对 key 和 SDPA_MATH_IMPL=torch；显式 MATH 路径消费。thead_fast_level 不在此原件的后端验证范围。（[来源](../../thead-ppu-c2.md)，定位 第 2 节路径判定和第 5 节备注，CUDA 成对 key / SDPA_MATH_IMPL=torch）
- **前向 / 反向** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
