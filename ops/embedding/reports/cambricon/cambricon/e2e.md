# embedding · cambricon · 端到端

<!-- profile-report:begin -->
适用范围为 `cambricon`，实现方式为 原生 index_select 与 embedding_backward 委托。

证据等级 **C1**，审阅状态 **未声明**。

- **端到端** 历史mini-decoder最小消费者，注入8次，logits与两级梯度diff=0，greedy=1.00；非真实引擎，未证明当前安装候选栈（[来源](../../cambricon.md)，定位 1. 环境与5. 验证结果 / 应用层）
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本页补录 [Cambricon 原始平台报告](../../cambricon.md) 的第1、4、5节，没有重跑设备。历史实测日期为2026-09-24，dispatch与性能复测为2026-09-25。

| 项目 | 历史原件记录 | 范围 |
|---|---|---|
| 软件栈 | Torch2.11.0+cpu、torch_mlu1.33.1+torch2.11.0、FlagGems5.3.5 | 原件第1节 |
| 消费者 | mini-decoder，nn.Embedding + 2层MLP，bf16，4 prompts×48 tokens | 最小消费者C1 |
| 注册 | AutogradPrivateUse1 | 原件第4节 |
| 应用命中 | 8次 | 与op层5次分开登记 |
| 对照 | logits diff=0、greedy一致率1.00、embedding与首层linear梯度diff=0 | 原件第5节 |
| FlagGems配合 | 原件登记 `flag_gems.only_enable(['gelu'])` 生效 | 不能据此推断当前版本API签名 |

历史原件列出 `python3 test/framework_level.py cambricon`，执行目录为算子目录。复测前核对当前脚本CLI与环境。公共多平台报告曾混入平头哥的“FlagGems缺证”和 `--impl thead-ppu` 表述，本页依据Cambricon独立原件更正摘要。

当前 [环境锁](../../../../../configs/env/cambricon.lock.yaml) 与上述历史软件版本不同。历史C1保留其原范围，不能证明当前安装候选栈通过，也没有真实引擎C2声明。缺少完整版本指纹对应的新实测、应用逐次计时与当前wheel的安装回传，均需在复测时补录。
