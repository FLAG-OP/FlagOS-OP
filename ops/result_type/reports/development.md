# result_type · 开发

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>torch（不注册）；P800 无 fp64，float64 黄金用例按设备能力 skip（7 pass / 0 fail / 1 skip）。 | [cambricon](cambricon/cambricon/README.md)<br>experimental · torch | — | — |
| dtype | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>当前代码列bf16/fp16/fp32/fp64/int8/int32/int64/bool；历史P800明确无fp64并跳过对应黄金用例，不把代码枚举当… | [cambricon](cambricon/cambricon/development.md)<br>测试定义为bf16/fp16/fp32/fp64/int8/int32/int64/bool共8 dtype的64对提升矩阵 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义两输入均为(2,)的类型提升矩阵；输出是dtype元数据，形状不参与数值输出；不把代码矩阵当作P800实测明细 | [cambricon](cambricon/cambricon/development.md)<br>契约只返回公共dtype；测试定义为两输入shape=(2,)的8×8类型提升矩阵，不据此外推所有标量重载 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>纯 dtype 函数，不可 A1 注册 | [cambricon](cambricon/cambricon/development.md)<br>纯 dtype 函数，不可 A1 注册 | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>输出ScalarType元数据，不产生Tensor反向图，梯度不适用 | [cambricon](cambricon/cambricon/development.md)<br>纯dtype元数据契约，无数值tensor输出与梯度，反向数值测试不适用 | — | — |
| 端到端 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>P800历史复验应用层等价torch API子进程PASS；按设计不注册，属直接应用消费，不声明A1注入命中或真实引擎 | [cambricon](cambricon/cambricon/e2e.md)<br>当前交付停在C0；framework脚本只有原生前向，未归因消费仓库目标实现，无基线/实现对拍，不能形成C1 | — | — |
| 证据等级 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C0 | [cambricon](cambricon/cambricon/e2e.md)<br>C0 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未列入候选包 | [cambricon](cambricon/cambricon/README.md)<br>未列入候选包 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 算子开发报告: result_type

> **环境口径**：本报告记录 2026-09-18 的历史交付快照（Python 3.10.20、torch 2.7.1、torch_mlu 1.29.2、Triton 3.2.0）。当前复验环境与平台支持范围以 [软硬件环境版本汇总](../../../docs/environments.md)、[算子目录](../../../ops/README.md) 和当前 `REPORT.md` 为准；报告中的 `PrivateUse1` 结果属于兼容性记录，当前 canonical key 为 `AutogradPrivateUse1`。


| 项 | 值 |
|---|---|
| 算子名称 | `result_type`（dtype 元数据类） |
| 实现路线 / 开发级别 | **自用/实验** / **torch 级** |
| 目标设备 | `cambricon`（MLU590-M9） |
| 日期 / 状态 | 2026-09-18 / 定稿 |

> **2026-10-12 维护记录**：`register_a1` 已升级为 `counter + platform` 契约；canonical key 为 `AutogradPrivateUse1`，历史 `PrivateUse1` 结论保留为兼容 key。该算子仍保持 `NotImplementedError`，不强行注册。见 PR #25。

### 1. 环境配置

MLU590-M9 ×8；torch 2.7.1+cpu / torch_mlu 1.29.2 / triton 3.2.0+mlu /
flag_gems 5.3.5；dispatch key `PrivateUse1`；vLLM 未安装。
`check_env --device cambricon` → OK。

### 2. 算子定义

`aten::result_type`：两输入在 PyTorch 类型提升下的公共 dtype。判定口径：公共 dtype 相等。

### 3. 实现说明

[kernel/torch_level.py](../kernel/torch_level.py)；Triton/硬件级不适用
（见 [kernel/README.md](../kernel/README.md)）。

| 级别 | 状态 |
|---|---|
| torch 级 | ✅ |
| Triton 级 | ⬜ 不适用 |
| 硬件级 | ⬜ 不适用 |

### 4. 验证结果

| 层级 | 结果 | 明细 |
|---|---|---|
| kernel 层 | ✅ | 8 dtype × 8 dtype 提升矩阵（64 项） |
| 框架层 | ✅ | —（result_type 为纯函数，不可 A1 注册） |
| 应用层 | ✅ | 子进程前向正常/一致 |
| 黄金 | ✅ | 8/8 |

### 5. 性能

0.0013ms（该类算子为元数据/同步操作，非带宽/算力受限）。

### 6. 已知问题与风险

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| 1 | 无设备码 | 无 Triton 实现 | 语义使然 |
| 2 | vLLM 未安装 | 应用层等价验证 | 环境限制 |

### 7. 结论

适用层验证通过，8/8 黄金通过；注册/框架层为 N/A。后续：真实 vLLM 应用层。

### P800（p800-kunlunxin）复验（2026-10-26）

- 平台呈现：XMLIR 将 XPU 呈现为 CUDA（`device.type == "cuda"`）。
- A1 拦截：按设计不注册（自用/实验路线）。
- 实现路径：torch（不注册）。
- 三层验证：kernel 与应用等价路径全绿；按设计不做 A1 注册。
- 黄金：7/7 + 1 skip，0 fail。
- 性能：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0）。
- 绑定细节与平台差异见 [PLATFORM.md](../PLATFORM.md)，合并流程见 [MERGE.md](../MERGE.md)。

### 附录: 复现命令

```bash
cd ops/result_type
python3 example.py cambricon
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl torch --device mlu
```

</details>
