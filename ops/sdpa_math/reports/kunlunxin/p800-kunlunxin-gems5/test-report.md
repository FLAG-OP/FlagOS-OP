# sdpa_math · p800-kunlunxin-gems5 · 测试

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C2**，审阅状态 **未声明**。

- **Kernel** 本栈52case，O最大误差1.95e-3、P 3.91e-3，哨兵/dropout/错误路径通过（[来源](../../../../../docs/flaggems5-p800-retest.md)，定位 第1节生产路径、第2.1节三层测试及2.2节黄金精度的5.0结果）
- **Op** 本栈22项，含6组gradcheck、F.sdpa(MATH)拦截、fused backward（[来源](../../../../../docs/flaggems5-p800-retest.md)，定位 第1节生产路径、第2.1节三层测试及2.2节黄金精度的5.0结果）
- **Framework** 真实vLLM prefill消费8次，总计数9；另记8次profiling_fake_meta回退，输出匹配（[来源](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，定位 counts.sdpa_math, sdpa.calls, sdpa.fallbacks, output_match）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
