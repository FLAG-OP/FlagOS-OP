# scatter_ PLATFORM

## 真武810E / thead-ppu-sail161（2026-12-03）

基于 PR62 的 int64 stride 地址计算，PPU Triton 256-lane masked tile，标量先按目标dtype转设备单元素buffer；调用前 bounds reduction+同步，无覆盖overload内fallback。

功能验证通过；C1消费者；首份性能基线独立复测通过，待项目验收。
详见 [真武报告](reports/thead-ppu.md)。
