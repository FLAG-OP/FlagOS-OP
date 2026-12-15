# sdpa_math · ascend910-c2-vllm · 端到端

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBackend（aten math，未启用 Triton/FlagGems）。

证据等级 **C2**，审阅状态 **complete-pending-review**。

- **端到端** 2026-10-31真实引擎三跑，同MATH路径token6/6一致；correctness1440/measured1200次消费；单请求范围、管理方待审阅。（[来源](../../c2_ascend910.md)，定位 第 2、3、10 节及已知边界）
- **证据等级** C2

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [ops/sdpa_math/reports/c2_ascend910.md](../../c2_ascend910.md)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。

## 本环境历史证据复核

2026-12-15 按原件核对，本次没有运行设备实验。

| 项目 | 可核实结论与范围 |
|---|---|
| 注册 | FLAGOS_SDPA_MATH_ATTN=1 指定引擎 attention 补丁，inject显式FLAGOS_A1_IMPL=torch；FlagGems与Triton未用于该引擎路径。 |
| 实际消费 | 同MATH路径EngineCore 2880次=correctness1440+warmup240+measured1200；主进程probe1独立，不混入引擎命中。 |
| 结果对照 | 同MATH路径6/6 prompt生成token逐位一致；93个prompt token logprob最大差0.169592、均差0.021703 nats，阈值0.5。相对原生融合注意力仅5/6 prompt一致。 |
| 性能 | 同MATH路径inject/baseline_math中位比1.0634；相对原生融合注意力inject/baseline=1.2876。warmup1+repeats5，均为模型墙钟，不能作为算子加速比。 |

历史报告见 [C2 叙述](../../c2_ascend910.md)，包含对应原始 summary、独立重判结果和复现命令。原始 summary 的旧 profile 标签通过 acceptance_redecide corrections 显式更正，原件保持不变。

本页保持既有等级与管理方待审阅状态。局部测试、黄金、梯度、安装版验收分别登记，模型输出一致不补足缺失的独立证据。
