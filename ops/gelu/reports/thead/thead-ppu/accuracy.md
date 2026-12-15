# gelu · thead-ppu · 精度

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 Triton 自研（#11/#15 防护 + geluFIX 写法规约）。

证据等级 **C1**，审阅状态 **未声明**。

- **黄金** triton: [gelu:triton@cuda:6] 150/150 PASS, worst=9.766e-04；native: [gelu:native@cuda:6] 150/150 PASS, worst=9.766e-04（[来源](../../../REPORT.md#original-report)，定位 thead-ppu 三层命令对应的验证矩阵 / 黄金（Ascend 平台记录之前））
- **精度** triton: [gelu:triton@cuda:6] 150/150 PASS, worst=9.766e-04；native: [gelu:native@cuda:6] 150/150 PASS, worst=9.766e-04（[来源](../../../REPORT.md#original-report)，定位 thead-ppu 验证矩阵 / 黄金实测误差）

[返回环境首页](README.md) · [查阅历史精度材料](../../accuracy.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 黄金与负尾回放

| 历史记录 | 判据及结果 | 原始材料 |
|---|---|---|
| 真武卡 6，黄金对拍 | Triton 与原生各 150/150，通过记录的最差误差均为 9.766e-04 | [黄金校验](../../accuracy.md#original-report) |
| 2026-11-27，负尾初测 | 原报告列出 none、tanh 的前向与反向共 4 项。反向判据后来修订 | [初测及修订说明](../../accuracy.md#original-report) |
| 2026-11-30，提交 `8878bf0` | 修正反向参考，区分官方饱和值与可表示区，8 项数值检查通过。可表示区 none 反向相对误差为 4.384e-06 | [复核记录](../../accuracy.md#original-report) |

初测容差曾漏过全零梯度。复核时应同时保留官方结果和独立高精度对照，并检查置零突变是否被检出。`+inf` 只记录观察值，不计入通过数。
