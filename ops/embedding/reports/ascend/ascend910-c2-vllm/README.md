# embedding · ascend910-c2-vllm

<!-- profile-report:begin -->
稠密 embedding 前向和 dense backward。

- 实现路径为 C2 引擎前向调用原生 index_select，独立于 Triton gather 探针路径。
- 证据等级为 **C2**，审阅状态为 **PASS**。
- 发布状态为 **安装候选 ascend910 的补充证据**。
- 已验证范围为 vLLM-Ascend 真实 EngineCore 双跑 2026-10-31 @1dc1d8c，aten::embedding 前向命中 97 次、注入前后 token 逐位一致，已按任务 38 验收范围通过审阅。

[源码验收记录](https://github.com/FLAG-OP/FlagOS-OP/issues/38#issuecomment-6598936875)仅适用于上述实验范围。安装验收单独记录。

环境入口为 [设备 profile](../../../../../configs/devices/ascend910-c2-vllm.yaml)、[环境锁](../../../../../configs/env/ascend910-c2-vllm.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
