# sdpa_math · ascend910-c2-vllm · 精度

<!-- profile-report:begin -->
适用范围为 `ascend910-c2-vllm`，实现方式为 Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBackend（aten math，未启用 Triton/FlagGems）。

证据等级 **C2**，审阅状态 **complete-pending-review**。

- **黄金** 暂无独立摘要
- **精度** 同MATH路径6/6 prompt生成token逐位一致；93个prompt token logprob最大差0.169592、均差0.021703 nats，阈值0.5。相对原生融合注意力仅5/6 prompt一致。（[来源](../../c2_ascend910.md)，定位 第 2 节三跑结果）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
