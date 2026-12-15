# native_layer_norm · thead-ppu-c2

<!-- profile-report:begin -->
aten::native_layer_norm 原语（台账 13,593 次; 与 layer_norm 配对验证）。

- 实现路径为 native 委托（native_layer_norm_backward 反向）。
- 证据等级为 **C2**，审阅状态为 **PASS**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 真实 vLLM EngineCore 在 thead-ppu-c2 上经 CUDA 基键注入，2026-11-28 初测、2026-12-01 复测，双模型 token 逐位一致。tiny-Llama 生成阶段 0 次、worker 总计 0 次，tiny-GPT-2 生成阶段 85 次、worker 总计 95 次。layer_norm 与 native_layer_norm.out 属同一调用链。

环境入口为 [设备 profile](../../../../../configs/devices/thead-ppu-c2.yaml)、[环境锁](../../../../../configs/env/thead-ppu-c2.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
