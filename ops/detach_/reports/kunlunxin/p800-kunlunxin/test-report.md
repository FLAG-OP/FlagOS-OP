# detach_ · p800-kunlunxin · 测试

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 torch（不注册）；按设计不可 A1 注册（autograd key 语义），P800 仅 kernel/应用等价验证。

证据等级 **C0**，审阅状态 **未声明**。

- **Kernel** PASS（[来源](../../test-report.md#original-report)，定位 7. P800（p800-kunlunxin）复验（2026-10-26） / kernel 层）
- **Op** PASS；按设计不注册；历史脚本结果，不提升当前 C0 证据等级（[来源](../../test-report.md#original-report)，定位 7. P800（p800-kunlunxin）复验（2026-10-26） / 框架层）
- **Framework** PASS（等价 torch API 子进程）；历史脚本结果，不提升当前 C0 证据等级（[来源](../../test-report.md#original-report)，定位 7. P800（p800-kunlunxin）复验（2026-10-26） / 应用层）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
