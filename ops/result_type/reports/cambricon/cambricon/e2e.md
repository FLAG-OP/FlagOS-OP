# result_type · cambricon · 端到端

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 experimental · torch。

证据等级 **C0**，审阅状态 **未声明**。

- **端到端** 当前交付停在C0；framework脚本只有原生前向，未归因消费仓库目标实现，无基线/实现对拍，不能形成C1（[来源](../../../test/framework_level.py)，定位 run(profile) 与其原生前向子进程；结合已登记evidence.basis核对）
- **证据等级** C0

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
