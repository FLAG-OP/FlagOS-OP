# sdpa_math · p800-kunlunxin · 测试

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** PASS：52 组（16 shape × 3 dtype + 全遮蔽/哨兵/dropout/错误路径）×4 profile（[来源](../../test-report.md#original-report)，定位 明确含 p800-kunlunxin 的 kernel 层 结果行）
- **Op** PASS：22 项（四模式拦截 · 注册=直调逐位 · P800 fused backward · gradcheck · F.sdpa(MATH)）（[来源](../../test-report.md#original-report)，定位 明确含 p800-kunlunxin 的 框架层 结果行）
- **Framework** PASS：8-9 项（mini-decoder + 概率图消费者双跑）（[来源](../../test-report.md#original-report)，定位 明确含 p800-kunlunxin 的 应用层 结果行）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
