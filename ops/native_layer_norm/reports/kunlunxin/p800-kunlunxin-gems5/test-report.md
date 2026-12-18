# native_layer_norm · p800-kunlunxin-gems5 · 测试

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 P800 native 委托与组合实现。

证据等级 **C1**，审阅状态 **PASS**。

- **Kernel** {'ok': True, 'max_err': 0.0004882812, 'sentinel': 'deterministic+sensitive', 'latency_ms': 0.0568, 'native_latency_ms': 0.0564, 'GBps': 1181.67}（[来源](../../example_p800-kunlunxin.log)，定位 P800（PR #68））
- **Op** {'ok': True, 'registered': 'aten::native_layer_norm@AutogradCUDA', 'intercepted_calls': 4, 'public_layer_norm_hits': 1, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}（[来源](../../example_p800-kunlunxin.log)，定位 P800（PR #68））
- **Framework** {'ok': True, 'consumer': 'pre-LN block (LN+Linear+GELU+Linear, bf16)', 'logits_diff': 0.0, 'greedy_match': True, 'grad_max_diff': 0.0, 'native_layer_norm_calls': 8}（[来源](../../example_p800-kunlunxin.log)，定位 P800（PR #68））

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
