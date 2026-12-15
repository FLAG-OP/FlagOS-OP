# sdpa_math · p800-kunlunxin · 精度

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** 175/175，worst abs=3.906e-3（bf16）；fp32/mask/dropout 回退（[来源](../../test-report.md#original-report)，定位 3.1 三方对照 / P800 fast（cuda:1））
- **精度** 175/175，worst abs=3.906e-3（bf16）；fp32/mask/dropout 回退（[来源](../../test-report.md#original-report)，定位 3.1 三方对照 / P800 fast（cuda:1））

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
