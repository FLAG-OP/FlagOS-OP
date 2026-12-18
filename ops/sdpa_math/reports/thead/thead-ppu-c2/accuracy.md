# sdpa_math · thead-ppu-c2 · 精度

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 历史 C2 使用 torch_level ATen 组合（SDPA_MATH_IMPL=torch）；dev fast 路径独立记录。

证据等级 **C2**，审阅状态 **PASS**。

- **黄金** 暂无独立摘要
- **精度** 固定 prompt_ids=[1,5,6,7]、seed=20260823，8个生成 token 逐位一致；局部浮点误差未记录。（[来源](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 baseline, injected.aten_hits, assertions, explicit_path）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
