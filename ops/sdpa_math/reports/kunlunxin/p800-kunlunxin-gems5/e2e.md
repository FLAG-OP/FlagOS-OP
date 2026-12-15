# sdpa_math · p800-kunlunxin-gems5 · 端到端

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C2**，审阅状态 **未声明**。

- **端到端** 真实 vLLM 双跑 2026-10-29（random-qwen3-tiny），输出逐位一致，sdpa_math 真实 prefill 消费 8（[来源](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)，定位 engine, model, counts, sdpa.calls, output_match）
- **证据等级** C2

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 2026-10-29 引擎消费与独立梯度样本

[共享vLLM原件](../../../../../tests/framework_level/evidence/p800-kunlunxin-gems5-2026-10-29.json) 记录random-qwen3-tiny双跑。输出匹配，embedding总计19次、sdpa_math总计9次。sdpa.calls另记录真实prefill8次，8次fallback标为profiling_fake_meta，三组数字用途不同。

| 项目 | 已归档值 | 原件定位 |
|---|---|---|
| 真实消费采样 | qlen6，heads4，kv_heads2，head_size64，causal | sdpa.prob_sample |
| 概率形状 | [1,4,6,6]，行和最大偏差0.0098876953125 | sdpa.prob_sample |
| 独立梯度参考 | bf16对CPU float64 native math | sdpa.grad |
| O/P绝对差 | 0.007622 / 0.009923 | sdpa.grad |
| dQ/dK/dV绝对差 | 0.007492 / 0.011343 / 0.016317 | sdpa.grad |
| 联合双跑耗时 | baseline22.9891秒 / injected26.5759秒 | latency_s |

梯度样本独立于推理消费，不表述为vLLM反向训练。O最大相对差1.70466需要结合近零值及绝对误差解释，原件未给完整逐元素分布和容差公式，保留该数值。另据[本栈兼容复测报告](../../../../../docs/flaggems5-p800-retest.md)第2节，5.0侧确有52项kernel、22项Op及175项黄金的独立复测汇总。当前框架harness对p800 profile显式指定impl=p800，映射p800_fast_level，原始JSON未单列backend字段。安装版paired keys、真实命中及数值仍需实机自测。
