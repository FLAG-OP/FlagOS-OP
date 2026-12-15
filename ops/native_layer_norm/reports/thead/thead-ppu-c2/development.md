# native_layer_norm · thead-ppu-c2 · 开发

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 native 委托（native_layer_norm_backward 反向）。

证据等级 **C2**，审阅状态 **PASS**。

- **dtype** 暂无独立摘要
- **shape / 布局** 暂无独立摘要
- **注册与分发** 历史 C2 在 CUDA 基键注入 aten::native_layer_norm.out；由 layer_norm 直调显式 .out 成对计数。安装包注册键和计数另需回收实机报告。（[来源](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 models.*.generation_window_hits, engine_worker_hits, output_match, tokens_*; hit_attribution.by_pid）
- **前向 / 反向** 暂无独立摘要

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
