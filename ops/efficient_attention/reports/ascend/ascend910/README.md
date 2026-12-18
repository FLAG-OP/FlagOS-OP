# efficient_attention · ascend910

<!-- profile-report:begin -->
六返回值主入口 aten::_efficient_attention_forward，包含 issue #73 适配。

- 实现路径为 A1 双键（AutogradPrivateUse1+PrivateUse1）→ 稠密 BSHD 组装 → FlagGems _scaled_dot_product_efficient_attention（函数直调，BHSD）+ max_seqlen/philox 契约。
- 证据等级为 **C1**，审阅状态为 **PASS**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 kernel/op/framework 三层全绿 + 探针 a1_registered 直调六返回值入口（fp16/bf16/fp32/causal fp16 数值通过）；原生路径 CPU fallback NotImplementedError 保留对照；dropout/packed/window/SQ≠SK bottom-right 显式拒绝（范围登记）。

[源码验收记录](https://github.com/FLAG-OP/FlagOS-OP/issues/73#issuecomment-7609625831)仅适用于上述实验范围。安装验收单独记录。

环境入口为 [设备 profile](../../../../../configs/devices/ascend910.yaml)、[环境锁](../../../../../configs/env/ascend910.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
