# sdpa_math · p800-kunlunxin-gems5 · 精度

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C2**，审阅状态 **未声明**。

- **黄金** 本栈175/175，worst=3.906e-3（[来源](../../../../../docs/flaggems5-p800-retest.md)，定位 第1节生产路径、第2.1节三层测试及2.2节黄金精度的5.0结果）
- **精度** 独立bf16样本对CPU float64参考，O/P最大绝对差0.007622/0.009923；近零O相对差1.70466，不能只按最大相对差推断失败（[来源](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，定位 sdpa.grad）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
