# embedding · p800-kunlunxin · 端到端

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 原生 row-gather 与反向补偿。

证据等级 **C1**，审阅状态 **未声明**。

- **端到端** nn.Embedding+MLP 最小消费者基线/注入对照，logits与梯度差0，贪心一致率1.00；不含本栈真实引擎（[来源](../../../REPORT.md#original-report)，定位 验证矩阵（三层，P800） / 应用层）
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 历史最小消费者与精度范围

本页据 [P800 三层矩阵](../../../REPORT.md#original-report) 补录历史源码验证。该矩阵的入口明确使用 `p800-kunlunxin`，不借用 gems5 的真实引擎结果。

| 项目 | 已归档结果 | 来源定位 |
|---|---|---|
| 前向与反向 | FP32/FP16/BF16 前向20/20误差0，反向6/6误差0 | REPORT 的验证矩阵（三层，P800） |
| 黄金 | 174/174，worst=0 | 同矩阵黄金行 |
| 实际消费 | nn.Embedding+MLP，FlagGems enabled，A1拦截5次 | 同矩阵 A1 op 与应用层 |
| 基线与注入 | logits、梯度差0，贪心一致率1.00 | 同矩阵应用层 |
| 已失效数据 | bench_dispatch 的A1耗时作废，旧脚本没有持有Library | REPORT 遗留问题4 |

完整命令按原报告从算子目录运行。历史矩阵没有逐case原始日志和消费者阶段计数拆分，不能据此补造日志。该栈继续按C1解释，安装候选的梯度和生命周期需要独立回收自测。
