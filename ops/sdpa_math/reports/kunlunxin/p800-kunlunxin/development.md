# sdpa_math · p800-kunlunxin · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin`，实现方式为 kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 历史测试表列出 bf16；具体方向、布局和容差见定位章节，不外推所有输入（[来源](../../test-report.md#original-report)，定位 2026-10-02 FlagOS 端到端复验（p800-kunlunxin · C1 mini consumer） / 精度结果）
- **shape / 布局** C1消费者为4层D128、GQA8/2、FFN256、vocab1024；前向B1/S256、B2/S128，训练B1/S128，生成B1/S96（[来源](../../e2e_flagos_p800-kunlunxin.json)，定位 native.model, performance）
- **注册与分发** 2026-10-01 P800复验使用 AutogradCUDA+CUDA 成对注册，22/22 Op项通过（[来源](../../test-report.md#original-report)，定位 2026-10-01 P800复验 / A1）
- **前向 / 反向** P800 fp16 causal GQA 的 dO+dP fused backward 对 native 最大差3.91e-3，另含6组fp64 gradcheck（[来源](../../test-report.md#original-report)，定位 3.3 框架层与2026-10-01 P800复验）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
