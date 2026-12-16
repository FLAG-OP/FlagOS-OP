# native_layer_norm · ascend910-c2-vllm

<!-- profile-report:begin -->
aten::native_layer_norm 原语（台账 13,593 次; 与 layer_norm 配对验证）。

- 实现路径为 同式组合三元组（mean/rstd fp32）+ 原生反向（双键注册）。
- 证据等级为 **C2-routing-boundary**，审阅状态为 **PASS**。
- 发布状态为 **候选实测环境 ascend910，尚未批准**。
- 已验证范围为 真实 vLLM-Ascend 双跑与引擎内定向探针 2026-12-08（profile ascend910-c2-vllm, 两模型）：baseline/injected token 逐位一致；模型前向绕过该入口（公开 layer_norm 被 A1 拦截走组合），引擎内同输入探针可调通；C2-routing-boundary（非完整 C2，按路由边界验收）。

[源码验收记录](https://github.com/FLAG-OP/FlagOS-OP/issues/72#issuecomment-7588851188)仅适用于上述实验范围。安装验收单独记录。

环境入口为 [设备 profile](../../../../../configs/devices/ascend910-c2-vllm.yaml)、[环境锁](../../../../../configs/env/ascend910-c2-vllm.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
