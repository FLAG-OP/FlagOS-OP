# detach_ · cambricon · 测试

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 experimental · torch。

证据等级 **C0**，审阅状态 **未声明**。

- **Kernel** PASS（24 项）（[来源](../../test-report.md#original-report)，定位 历史 cambricon 环境及测试范围（P800 复验之前） / kernel 层）
- **Op** detach_ 非 backend dispatch，不可 A1 注册；历史脚本结果，不提升当前 C0 证据等级（[来源](../../test-report.md#original-report)，定位 历史 cambricon 环境及测试范围（P800 复验之前） / 框架层（注册/拦截））
- **Framework** PASS；历史脚本结果，不提升当前 C0 证据等级（[来源](../../test-report.md#original-report)，定位 历史 cambricon 环境及测试范围（P800 复验之前） / 应用层）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
