# native_layer_norm · thead-ppu-c2 · 性能

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 native 委托（native_layer_norm_backward 反向）。

证据等级 **C2**，审阅状态 **PASS**。

- **性能** 引擎生成观测 tiny-Llama baseline 0.2717s / injected 0.3377s，tiny-GPT-2 0.2717s / 0.4448s；无重复采样统计，不能推断算子加速比。（[来源](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 models.*.latency_s）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
