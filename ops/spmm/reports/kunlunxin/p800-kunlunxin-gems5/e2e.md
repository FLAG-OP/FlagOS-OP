# spmm · p800-kunlunxin-gems5 · 端到端

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失败, 见 ops/spmm/PLATFORM.md §2）。

证据等级 **C1**，审阅状态 **未声明**。

- **端到端** 最小消费者；✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次（[来源](../../../REPORT.md#original-report)，定位 p800-kunlunxin-gems5（2026-11-30, 真机物理 XPU2） / 应用层）
- **证据等级** C1

C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。

[返回环境首页](README.md) · [查阅历史端到端材料](../../../REPORT.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 历史最小训练消费者与环境标识差异

[具名测试报告](../../test-report.md#original-report) 的平台2将2026-11-30/12-01实验归于本profile，物理XPU2映射cuda:1。2层GCN使用4k节点FP32，基线index_add回退与A1注入双跑，输出、传播、两级梯度差均为0，注入10次。

后续训练replica使用16384节点×64维、密度0.004、nnz1074350，20步SGD。同图同种子独立三跑，目标SpMM基线命中0，分块及不分块各40。报告记录loss轨迹逐位一致，分块步时137.9ms、峰值812.7MiB，基线134.3ms/827.7MiB，不分块137.6ms/831.6MiB。

原始 [baseline](../../gowalla_p800_base.json)、[分块](../../gowalla_p800_inj_chunked.json)、[不分块](../../gowalla_p800_inj_full.json) 的顶层profile却均写成 `p800-kunlunxin`，与具名报告的 `p800-kunlunxin-gems5` 不一致。本页保留矛盾并以具名报告转述历史结果，不能据此确认原件对应的软件栈或安装版环境。后续须补环境指纹或由原实验方核实，原件保持原样。

源码只在AutogradCUDA拦截训练入口，inference_mode零命中并进入报cusparseCreate错误的原生路径。C1范围沿用原登记，真实训练框架集成与安装版验收各自核对，单卡小训练步足以验证本算子消费。
