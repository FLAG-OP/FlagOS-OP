# sdpa_math · ascend910-c2-vllm

<!-- profile-report:begin -->
私有 SDPA math 后端，同时返回完整概率图。

- 实现路径为 Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBackend（aten math，未启用 Triton/FlagGems）。
- 证据等级为 **C2**，审阅状态为 **PASS**。
- 发布状态为 **安装候选 ascend910 的补充证据**。
- 已验证范围为 vLLM-Ascend 真实 EngineCore 三跑 2026-10-31 @1dc1d8c，同路径 baseline_math↔inject token 6/6 位级一致、MATH 路径命中 2880，已按任务 38 验收范围通过审阅。

[源码验收记录](https://github.com/FLAG-OP/FlagOS-OP/issues/38#issuecomment-6598936875)仅适用于上述实验范围。安装验收单独记录。

环境入口为 [设备 profile](../../../../../configs/devices/ascend910-c2-vllm.yaml)、[环境锁](../../../../../configs/env/ascend910-c2-vllm.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
