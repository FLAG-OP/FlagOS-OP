# sdpa_math · p800-kunlunxin-gems5 · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C2**，审阅状态 **未声明**。

- **dtype** 独立梯度复核记录为bf16，不外推其他dtype（[来源](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，定位 sdpa.grad.dtype）
- **shape / 布局** 真实prefill采样 qlen6、heads4、kv_heads2、head_size64、causal；概率形状[1,4,6,6]（[来源](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，定位 sdpa.prob_sample）
- **注册与分发** gems5复测A1厂商O/LSE+exact-P路径，框架harness显式选择impl=p800（[来源](../../../../../docs/flaggems5-p800-retest.md)，定位 第1节生产路径、第2.1节三层测试及2.2节黄金精度的5.0结果）
- **前向 / 反向** bf16对CPU float64 native math，dQ/dK/dV最大绝对差0.007492/0.011343/0.016317；独立梯度样本（[来源](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，定位 sdpa.grad）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
