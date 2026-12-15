# softmax · thead-ppu-c2 · 性能

<!-- profile-report:begin -->
适用范围为 `thead-ppu-c2`，实现方式为 native 委托（softmax.int 重载 + 解析反向）。

证据等级 **C2-routing-boundary**，审阅状态 **PASS**。

- **性能** 模型级基线 / 注入用时（秒）为 tiny-llama 0.2717 / 0.3377，tiny-gpt2 0.2717 / 0.4448，生成阶段未消费目标算子，不能归因为算子加速（[来源](../../e2e_vllm_c2_thead-ppu-c2.json)，定位 models.*.latency_s.base, models.*.latency_s.inj）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
