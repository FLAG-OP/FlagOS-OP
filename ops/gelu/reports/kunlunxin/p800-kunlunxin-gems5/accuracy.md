# gelu · p800-kunlunxin-gems5 · 精度

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 P800 native 委托与组合实现，Triton 显式可选。

证据等级 **C1**，审阅状态 **PASS**。

- **黄金** native 公共判据 143/144，BF16 tanh 反向保留 1 ULP 特例；Triton 144/144，ULP 对照 92/92。（[来源](../../test-report.md#original-report)，定位 P800（PR #68））
- **精度** native 公共判据 143/144，BF16 tanh 反向保留 1 ULP 特例；Triton 144/144，ULP 对照 92/92。（[来源](../../test-report.md#original-report)，定位 P800（PR #68））

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
