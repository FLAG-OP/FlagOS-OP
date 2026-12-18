# linear · ascend910-c2-vllm

<!-- profile-report:begin -->
aten::linear（affine 变换, 台账调用 74,944 次/427 模型）。

- 实现路径为 ATen 原生组合分解复用（addmm/mm; 双键 AutogradPrivateUse1+PrivateUse1）。
- 证据等级为 **C2**，审阅状态为 **PASS**。
- 发布状态为 **候选实测环境 ascend910，尚未批准**。
- 已验证范围为 真实 vLLM-Ascend 双跑 2026-12-08（profile ascend910-c2-vllm, vLLM 0.20.2 + vllm-ascend, SmolLM2-135M + tiny GPT-2, A1 双键注册 PrivateUse1 注入）：baseline/injected token 逐位一致；生成窗口命中 SmolLM2 2057 + GPT-2 153；已按任务 72 验收范围通过审阅。

[源码验收记录](https://github.com/FLAG-OP/FlagOS-OP/issues/72#issuecomment-7588851188)仅适用于上述实验范围。安装验收单独记录。

环境入口为 [设备 profile](../../../../../configs/devices/ascend910-c2-vllm.yaml)、[环境锁](../../../../../configs/env/ascend910-c2-vllm.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
