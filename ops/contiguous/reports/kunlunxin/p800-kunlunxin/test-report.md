# contiguous · p800-kunlunxin · 测试

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 Triton；转置路径在 P800 较慢（约 60.2 ms / 8.9 GB/s），正确性无损；后续可针对 XMLIR 重调 2D swizzle。

证据等级 **C2**，审阅状态 **未声明**。

- **Kernel** PASS（[来源](../../test-report.md#original-report)，定位 7. P800（p800-kunlunxin）复验（2026-10-26） / kernel 层）
- **Op** PASS；拦截 5 次（[来源](../../test-report.md#original-report)，定位 7. P800（p800-kunlunxin）复验（2026-10-26） / 框架层）
- **Framework** PASS；命中 2208 次，输出逐位一致（[来源](../../test-report.md#original-report)，定位 7. P800（p800-kunlunxin）复验（2026-10-26） / 应用层 C2）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
