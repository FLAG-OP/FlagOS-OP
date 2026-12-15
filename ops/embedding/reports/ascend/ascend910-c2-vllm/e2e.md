# embedding · ascend910-c2-vllm · 端到端

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 C2 引擎前向调用原生 index_select，独立于 Triton gather 探针路径。

证据等级 **C2**，审阅状态 **complete-pending-review**。

- **端到端** 2026-10-31真实引擎双跑，correctness48/measured40次消费，6/6 prompt token一致；离线重判保留complete-pending-review，未复跑NPU。（[来源](../../c2_ascend910.md)，定位 第 2、3、9 节及已知边界）
- **证据等级** C2

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。

- [ops/embedding/reports/c2_ascend910.md](../../c2_ascend910.md)

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。

## 本环境历史证据复核

2026-12-15 按原件核对，本次没有运行设备实验。

| 项目 | 可核实结论与范围 |
|---|---|
| 注册 | C2 采用 PrivateUse1 推理基键；AutogradPrivateUse1 被 vllm_ascend 预先注册而发生冲突，未用该键完成本引擎试验。 |
| 实际消费 | EngineCore总97次，init1 + correctness48 + warmup8 + measured40，主进程0，outside_windows=0；最小单请求范围。 |
| 结果对照 | 6条prompt各8生成token逐位一致；93个可比prompt token logprob最大差和均差均0。 |
| 性能 | 生成墙钟中位数 baseline0.2271s/inject0.2143s，比0.9436；warmup1+repeats5。模型级同链门禁，不能视为算子加速比。 |

历史报告见 [C2 叙述](../../c2_ascend910.md)，包含对应原始 summary、独立重判结果和复现命令。原始 summary 的旧 profile 标签通过 acceptance_redecide corrections 显式更正，原件保持不变。

本页保持既有等级与管理方待审阅状态。局部测试、黄金、梯度、安装版验收分别登记，模型输出一致不补足缺失的独立证据。
