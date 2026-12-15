# embedding · ascend910 · 端到端

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 CANN index_select 行采集委托；Triton gather 为开发探针路径。

证据等级 **C1**，审阅状态 **未声明**。

- **端到端** 2026-09-30 历史 nn.Embedding+TokenMLP 最小消费者，logits diff=0、top1=1.0、续写一致率1.0；无本环境真实引擎声明（[来源](../../../REPORT.md#original-report)，定位 验证矩阵（历史 Ascend 与 P800 复验记录）/ 应用层（ascend910））
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本页补录历史资料，没有重跑设备。原件为 [REPORT 的历史 Ascend 矩阵](../../../REPORT.md#original-report)，定位“验证矩阵（历史 Ascend 与 P800 复验记录）”中明确标记 ascend910 的行，日期为 2026-09-30。

| 项目 | 原件记录 | 适用范围 |
|---|---|---|
| 消费者 | nn.Embedding + TokenMLP | 最小消费者 C1 |
| 注入 | A1，AutogradPrivateUse1 | 历史 dev 环境 |
| 输出对照 | logits diff=0，top1=1.0，续写一致率1.0 | 历史应用层记录 |
| 算子层补充 | 拦截5次，注册与直调逐位一致，dense/scale_freq梯度err=0 | 不能将5次算子层计数当成应用层计数 |

原报告列出 `test/framework_level.py`，但这份历史记录没有独立保存应用层命中计数、完整版本指纹和逐次延时，复测前需核对当前脚本入口。当前 [环境锁](../../../../../configs/env/ascend910.lock.yaml) 还用于后续其他算子的交付，不能由本历史结果推断当前 wheel 的匹配版本已通过。

真实 vLLM-Ascend 的97次引擎命中属于独立 `ascend910-c2-vllm` 环境，本页没有将它计入 dev 环境的C1。安装候选仍需回收当前 wheel 的实机自测，管理审阅与发布批准分别登记。
