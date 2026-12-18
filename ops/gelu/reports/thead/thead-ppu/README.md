# gelu · thead-ppu

<!-- profile-report:begin -->
aten::gelu 的 none/tanh 前向与反向，包含 FlagFix #5867 修复迁移。

- 实现路径为 Triton 自研（#11/#15 防护 + geluFIX 写法规约）。
- 证据等级为 **C1**，审阅状态为 **未声明**。
- 发布状态为 **安装候选 thead-ppu-c2 的补充证据**。
- 已验证范围为 真武 810E 开发栈卡 6 的三层与 BF16 小型 FFN 基线、注入对照，见 ops/gelu/reports/test-report.md 的平头哥范围矩阵。

环境入口为 [设备 profile](../../../../../configs/devices/thead-ppu.yaml)、[环境锁](../../../../../configs/env/thead-ppu.lock.yaml)。

[开发](development.md) | [精度](accuracy.md) | [性能](performance.md) | [测试](test-report.md) | [端到端](e2e.md)

公共契约和使用方式见 [算子说明](../../../README.md)。

本 profile 的维护入口为 [manifest.yaml](manifest.yaml)，填写带来源的 summary 后重新生成导航，正文可独立维护。
<!-- profile-report:end -->

## 环境与适用范围

本页整理 2026 年 11 月的历史源码测试。开发栈为真武 PPU-ZW810E，锁中登记 Python 3.12.3、PyTorch 2.10.0、Triton 3.6.0 和 HGGC 13.0。该栈未安装 FlagGems，实测使用 A1 源码注册。

| 目标 | 入口 | 可以核对的结果 |
|---|---|---|
| 查看实现与限制 | [开发](development.md) | 近似模式、反向、注册键和推理边界 |
| 检查数值 | [精度](accuracy.md) | 黄金回归、负尾回放与修订的判据 |
| 选择形状 | [性能](performance.md) | 同一软件栈上的原生和 Triton 计时 |
| 复现实验 | [测试](test-report.md) · [端到端](e2e.md) | 三层脚本及小型 FFN 的结果 |

这些材料只支撑本环境的 C1 结论。其他环境的引擎证据与安装包测试各自独立。
