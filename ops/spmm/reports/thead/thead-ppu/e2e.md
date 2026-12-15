# spmm · thead-ppu · 端到端

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 index_add 组合自建（COO gather + fp32 累加）。

证据等级 **C1**，审阅状态 **未声明**。

- **端到端** C1最小消费者。fp32两层GCN（4k节点）独立子进程双跑，baseline命中0/injected命中10；输出diff=2.2352e-8，2步传播diff=5.8208e-10；本记录不声明真实引擎C2（[来源](../../test-report.md#original-report)，定位 平台1 thead-ppu / 范围矩阵 / framework及覆盖明细复审）
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
