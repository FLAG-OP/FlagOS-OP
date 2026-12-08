# scatter_ 真武性能分册


| 用例 | 延迟µs |
|---|---:|
| ops.scatter_.flaggems.128x4096 | 51.861 |
| ops.scatter_.flaggems.7x1031 | 52.875 |
| ops.scatter_.torch.128x4096 | 12.544 |
| ops.scatter_.torch.7x1031 | 12.658 |
| ops.scatter_.triton.128x4096 | 102.683 |
| ops.scatter_.triton.7x1031 | 98.818 |

首份基线独立复测20 OK；没有历史版本对比，不宣称加速。

详细范围、命令和限制见 [真武报告](thead-ppu.md)。
