# embedding · p800-kunlunxin-gems5 · 测试

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 原生 row-gather 与反向补偿。

证据等级 **C2**，审阅状态 **未声明**。

- **Kernel** 本栈20前向+6反向，误差0（[来源](../../../../../docs/flaggems5-p800-retest.md)，定位 第1节生产路径、第2.1节三层测试及2.2节黄金精度的5.0结果）
- **Op** 本栈A1拦截5次，hooked=direct逐位，dense/scale_freq梯度差0（[来源](../../../../../docs/flaggems5-p800-retest.md)，定位 第1节生产路径、第2.1节三层测试及2.2节黄金精度的5.0结果）
- **Framework** random-qwen3-tiny 真实vLLM双跑，embedding命中19，生成输出一致（[来源](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，定位 counts.embedding, output_match, model）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
