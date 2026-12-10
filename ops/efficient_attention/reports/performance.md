# 性能分册: efficient_attention（2026-12-10）

本交付聚焦六返回值契约与正确性（issue #73），未纳入中央性能基线
（perf_registry）。探针计时口径（20+30 独立采样）可在后续 consumer
集成时按需补充；底层 FlagGems efficient SDPA 的算子级性能见
`probes/ascend910_attention_probe.json` 的 flaggems 项。
