# _softmax · thead-ppu-c2

<!-- profile-report:begin -->
aten::_softmax 私有原语（与 softmax 配对; h2f 边界取证）。

- 实现路径为 native 委托（原语 + 解析反向）。
- 证据等级为 **C2-routing-boundary**，审阅状态为 **PASS**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 真实 vLLM EngineCore 双跑 2026-11-28/30（thead-ppu-c2 锁定栈, A1 基键 CUDA 直调注入; tiny-Llama + tiny-GPT-2 双 consumer）, 注入前后 token 逐位一致。**C2-routing-boundary 口径（评审 2026-11-30 第二轮第 1 点：完整 C2 必须有生成命中）**：引擎 前向命中位于 **warmup 前向**（EngineCore worker, 真实张量, tiny-Llama 4 + tiny-GPT-2 4（softmax 直调显式 .out 成对计数）; vLLM v1 采样路径 gumbel/log_softmax 不经 aten::softmax——贪心与有种子温度采样 均无生成命中, 窗口三段归因如实记录）; 完整 C2 待生成阶段真实 消费 softmax 的 consumer（如 spec-decode rejection sampler）。

环境入口为 [设备 profile](../../../../../configs/devices/thead-ppu-c2.yaml)、[环境锁](../../../../../configs/env/thead-ppu-c2.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
