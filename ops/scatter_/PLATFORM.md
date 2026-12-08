# scatter_ 平台绑定清单

> 本目录是 #62（P800）、#63（昇腾）、#76（真武）三处无归约 `scatter_.src` /
> `scatter_.value` 的**统一公共包入口**。公共部分保留一份，平台差异分文件。

## 1. 公共部分（平台无关，一份）

| 内容 | 位置 |
|---|---|
| 原生参考（判卷标准） | `reference.py` |
| 元数据/语义校验 | `validation.py` |
| 黄金规格与脚本 | `goldendata/`、`script/` |
| 整层测试用例 | `test/` |
| 包入口 / 平台选择 | `__init__.py`、`register.py` |
| 一键编排 / 性能 | `example.py` |

`register_a1(dispatch_key=None, counter=None, impl="triton", platform=None)`
是唯一注册入口，按 `platform` 选择后端；未显式指定时按运行时探测。

## 2. 平台绑定

| 平台 | 内核 | 注册键 | 设备探测 | 说明 |
|---|---|---|---|---|
| 真武 810E | `kernel/thead_ppu.py` | `CUDA` | PPU 设备名 | backend key，原生 autograd 维护版本 |
| 昆仑芯 P800 | `kernel/p800_kunlunxin.py` | `CUDA` | `torch_xmlir` | 承载自 PR #62 |
| 昇腾 910 | `kernel/ascend910.py` | `AutogradPrivateUse1` + `PrivateUse1` | `torch_npu` | 承载自 PR #63；fp64 走原生 |

## 3. 平台选择与隔离

- `ops.scatter_` 导入时不加载 Triton 或任何厂商运行时；
- 选择某平台时只导入该平台内核及其运行时，不加载另外两个平台的内核；
- 回归：`tests/unit/test_scatter_platform_select.py`（子进程隔离 + 后端模块映射）。

## 4. 各平台证据

- 真武：`reports/thead-ppu.md`、C2 `reports/c2-thead-ppu.json`；
- P800：`reports/p800-kunlunxin.md`（以 PR #62 原始报告为准，未在本机复跑）；
- 昇腾：`reports/ascend910.md`（以 PR #63 原始报告为准，未在本机复跑）。

不把某一平台的验证结果外推到另一平台。
