# 性能回归对比: thead-ppu-c2
生成时间: 2027-01-02T04:07:51.767287+00:00

- 阈值: WARN ≥ 20% · FAIL ≥ 30%（仅对 latency_ms 门禁）
- 基线: **不存在**（/workspace/ppu-development/perf/baselines/thead-ppu-c2.json）→ 全部标 NEW，不判失败

| case | 基线 ms | 本次 ms | Δ | 判定 | 附加指标 |
|---|---|---|---|---|---|
| ops.sigmoid.triton | — | 0.024 | — | NEW | GBps=1412.036 |

## 结论: OK
FAIL 0 · WARN 0 · NEW 1 · 共 1 条