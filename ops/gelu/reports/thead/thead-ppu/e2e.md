# gelu · thead-ppu · 端到端

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 Triton 自研（#11/#15 防护 + geluFIX 写法规约）。

证据等级 **C1**，审阅状态 **未声明**。

- **端到端** BF16 小型 FFN 基线与注入对照，logits 差为 0，Top-1 一致（[来源](../../test-report.md#original-report)，定位 平头哥范围矩阵 framework 行）
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 最小消费者对照

[消费者代码](../../../test/framework_level.py)用 BF16 小型 FFN 串起 Linear、GELU、Linear。输入由 CPU 随机种子 19 生成，shape 为 `[4, 48, 256]`。固定输入与权重，注册前后各运行前向、6 步续写和一次梯度计算。

| 核对项 | 历史记录 | 证据边界 |
|---|---|---|
| 输出 | logits 差为 0，Top-1 一致 | [测试原文](../../test-report.md#original-report)的 framework 行 |
| 消费计数 | 脚本要求前向及续写至少命中 7 次 | 该行原始输出被截断，未据此填写实际次数 |
| 梯度 | 脚本检查两层权重梯度差各小于 1e-2 | 原始摘录未完整保留两项实测值 |

该小型计算图支持 C1。复测时建议保存脚本完整输出中的 `gelu_calls`、`continuation_match` 和 `grad_max_diff`。
