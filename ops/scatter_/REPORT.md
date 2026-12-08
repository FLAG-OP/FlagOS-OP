# scatter_ REPORT

## 真武810E / thead-ppu-sail161（2026-12-03）

基于 PR62 的 int64 stride 地址计算，PPU Triton 256-lane masked tile，标量先按目标dtype转设备单元素buffer；调用前 bounds reduction+同步，无覆盖overload内fallback。

功能验证通过；C1消费者；首份性能基线独立复测通过，待项目验收。
详见 [真武报告](reports/thead-ppu.md)。

## C2 更新（2026-12-04，thead-ppu-sail161）

PASS；correctness 17、measured 85，详见 [C2证据](reports/c2-thead-ppu.json) 和 [报告](reports/thead-ppu.md)。

## 2026-12-05 平台整合与 overload 归因

`ops/scatter_/` 现为对外唯一公共包入口：`register_a1(platform=...)` 按平台选择
后端，公共 `reference.py` / `validation.py` / 黄金规格 / `example.py` 保留一份；
内核按平台分文件 `kernel/thead_ppu.py`（真武）、`kernel/p800_kunlunxin.py`（P800，
承载自 PR #62）、`kernel/ascend910.py`（昇腾，承载自 PR #63）。选择某平台时只加载
该平台内核与其运行时，平台隔离回归见 `tests/unit/test_scatter_platform_select.py`。

本次真实 vLLM 重采将 `scatter_.src` 与 `scatter_.value` 分别计数：
**src 命中 136 次，value 命中 0 次**，模型实际只走
`scatter_.src`。族级 correctness 17 / measured 85，
输出与 logprob 一致，性能门禁 OK。

证据：`reports/c2-thead-ppu.json`（run `overload-scatter-20261205`）。
