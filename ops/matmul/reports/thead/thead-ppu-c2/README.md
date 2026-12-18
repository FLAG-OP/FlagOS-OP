# matmul · thead-ppu-c2

<!-- profile-report:begin -->
aten::matmul（台账 41,595 次/285 模型; 公共骨架, PPU 首交付）。

- 实现路径为 native 委托（分形态组合反向）。
- 证据等级为 **C2-routing-boundary**，审阅状态为 **PASS**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 真实 vLLM EngineCore 双跑 2026-11-28/30（thead-ppu-c2 锁定栈, A1 基键 CUDA 直调注入; tiny-Llama + tiny-GPT-2 双 consumer）, 注入前后 token 逐位一致。**C2-routing-boundary 口径**：引擎前向 不自然消费 aten::matmul（注意力经 vendor 后端路由, 线性层走 aten::linear）→ 证据为引擎内定向消费探针（真实激活形态, baseline/injected 逐位对照, 生成/探针窗口分开归因）; 完整 C2 待模型前向实际消费 aten::matmul 的用例（手工 attention consumer, 附 worker 命中与输出对照）。

环境入口为 [设备 profile](../../../../../configs/devices/thead-ppu-c2.yaml)、[环境锁](../../../../../configs/env/thead-ppu-c2.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
