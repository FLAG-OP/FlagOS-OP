# sdpa_math · p800-kunlunxin-gems5

<!-- profile-report:begin -->
私有 SDPA math 后端，同时返回完整概率图。

- 实现路径为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。
- 证据等级为 **C2**，审阅状态为 **未声明**。
- 发布状态为 **候选实测，尚未批准**。
- 已验证范围为 真实 vLLM 双跑 2026-10-29（random-qwen3-tiny），输出逐位一致，sdpa_math 真实 prefill 消费 8。

环境入口为 [设备 profile](../../../../../configs/devices/p800-kunlunxin-gems5.yaml)、[环境锁](../../../../../configs/env/p800-kunlunxin-gems5.lock.yaml)。

实现依据为 [来源](../../../../../tests/framework_level/_aten_harness.py)，定位 p800 profile 设置 A1_SDPA_MATH_IMPL=p800；register.py 的 _IMPLS p800 映射。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
