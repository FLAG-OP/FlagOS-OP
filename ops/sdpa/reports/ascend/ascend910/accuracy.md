# sdpa · ascend910 · 精度

<!-- profile-report:begin -->
适用范围为 `ascend910`，实现方式为 Triton。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** 历史 Ascend 黄金265/265；不是其他平台397组记录（[来源](../../accuracy.md#original-report)，定位 标题 Ascend 910，2026-09-16；1.用例覆盖与2.结果）
- **精度** 36 组直测最大绝对误差 fp32 1.2e-7、fp16 9.8e-4、bf16 3.9e-3，三档均在容差内（[来源](../../test-report.md#original-report)，定位 3. 精度结果 / kernel 层直测）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
