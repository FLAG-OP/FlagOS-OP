# sdpa_math · p800-kunlunxin · 端到端

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C1**，审阅状态 **未声明**。

- **端到端** FlagGems GELU+A1的4层mini-LLM，拦截936次，logits差0.015625，top1=0.99375，8步贪心一致；训练梯度对照通过（[来源](../../test-report.md#original-report)，定位 2026-10-02 FlagOS 端到端复验（p800-kunlunxin · C1 mini consumer））
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 2026-10-02 最小消费者复验

[原始双跑JSON](../../e2e_flagos_p800-kunlunxin.json) 的profile为本环境。[历史测试报告](../../test-report.md#original-report) 的同名章节给出协议与936次A1命中。

消费者为4层Llama风格mini-LLM，D128、GQA8/2、FFN256、vocab1024，FlagGems只提供MLP的GELU，目标math入口用A1注入。第二输出概率进入注意力熵正则，覆盖前向、CE+entropy反向和8步贪心生成。

| 检查 | 实际对照 | 来源字段 |
|---|---|---|
| logits L∞ | 0.015625，原报告bf16容差0.02 | comparison.logits_linf |
| top1 | 0.99375，原报告阈值0.98 | comparison.top1_rate |
| 熵差 | 0.0008816719055175781 | comparison.entropy_abs |
| 贪心序列 | 一致 | comparison.greedy_sequence_match |
| embedding/q0/head梯度差 | 1.526e-5 / 3.81e-6 / 1.8311e-4 | comparison 的三个grad字段 |

JSON还保存前向、训练和生成的独立耗时，不能用单个case替代全输入性能。该实验按C1解释。完整引擎结果属于另一套gems5环境。
