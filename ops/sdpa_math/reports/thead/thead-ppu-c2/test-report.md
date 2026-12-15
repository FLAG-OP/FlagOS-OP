# sdpa_math · thead-ppu-c2 · 测试

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 历史 C2 使用 torch_level ATen 组合（SDPA_MATH_IMPL=torch）；dev fast 路径独立记录。

证据等级 **C2**，审阅状态 **PASS**。

- **Kernel** 暂无独立摘要
- **Op** 暂无独立摘要
- **Framework** 真实 vLLM EngineCore 消费 aten::_scaled_dot_product_attention_math，记录 20 次；双方显式固定 MATH 路径，默认 flash 路由不涵盖。原件未拆分生成窗计数。（[来源](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 baseline, injected.aten_hits, assertions, explicit_path）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
