# empty · 开发

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>torch（不注册）；不注册以避免与 empty_strided 递归；P800 仅 kernel/应用等价验证。 | [cambricon](cambricon/cambricon/README.md)<br>experimental · torch | — | — |
| dtype | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义bf16/fp16/fp32；仅说明代码输入范围，逐dtype实测值仍按P800原始报告 | [cambricon](cambricon/cambricon/development.md)<br>测试定义包含bf16/fp16/fp32；具体布局、方向和断言以run(profile)为准 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义(64,1024)、(1,14336)、(8,5000)、(7,4097)；仅说明代码用例范围，P800历史复验未存逐case明细 | [cambricon](cambricon/cambricon/development.md)<br>契约按size分配未初始化张量；历史元数据报告覆盖多shape、stride及零元素(0,5)，不比较未初始化值 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>按设计不注册，避免分配递归 | [cambricon](cambricon/cambricon/development.md)<br>按设计不注册，避免分配递归 | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>分配未初始化张量，不消费输入数值且没有待验证的输入梯度；仅保证元数据 | [cambricon](cambricon/cambricon/development.md)<br>未初始化分配契约，无输入数值依赖和对应反向算子；仅验元数据，不比较随机内存值 | — | — |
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

## 算子开发报告: empty

> **环境口径**：本报告记录 2026-09-18 的历史交付快照（Python 3.10.20、torch 2.7.1、torch_mlu 1.29.2、Triton 3.2.0）。当前复验环境与平台支持范围以 [软硬件环境版本汇总](../../../docs/environments.md)、[算子目录](../../../ops/README.md) 和当前 `REPORT.md` 为准；报告中的 `PrivateUse1` 结果属于兼容性记录，当前 canonical key 为 `AutogradPrivateUse1`。


| 项 | 值 |
|---|---|
| 算子名称 | `empty`（分配/元数据类） |
| 实现路线 / 开发级别 | **A1** / **torch 级**（无 Triton/硬件级） |
| 目标设备 | `cambricon`（MLU590-M9） |
| 日期 / 状态 | 2026-09-18 / 定稿 |

> **2026-10-12 维护记录**：`register_a1` 已升级为 `counter + platform` 契约；canonical key 为 `AutogradPrivateUse1`，历史 `PrivateUse1` 结论保留为兼容 key。该算子仍保持 `NotImplementedError`，不强行注册。见 PR #25。

### 1. 环境配置

MLU590-M9 ×8；torch 2.7.1+cpu / torch_mlu 1.29.2 / triton 3.2.0+mlu /
flag_gems 5.3.5；dispatch key `PrivateUse1`；vLLM 未安装。
`check_env --device cambricon` → OK。

### 2. 算子定义

`aten::empty`：分配 size 形状的未初始化张量，只保证元数据。**正确性只由元数据定义**。

### 3. 实现说明

[kernel/torch_level.py](../kernel/torch_level.py)：meta 推 stride + empty_strided。
[kernel/README.md](../kernel/README.md) 说明 Triton/硬件级为何不适用。

| 级别 | 状态 |
|---|---|
| torch 级 | ✅ |
| Triton 级 | ⬜ 不适用 |
| 硬件级 | ⬜ 不适用 |

### 4. 验证结果

| 层级 | 结果 | 明细 |
|---|---|---|
| kernel 层 | ✅ | 15 项元数据检查 |
| 框架层 | ✅ | — |
| 应用层 | ✅ | 子进程前向正常/逐位一致 |
| 黄金 | ✅ | 48/48（元数据） |

### 5. 性能

8192² fp32 分配：0.0107ms（分配器受限，仅可用性采样）。

### 6. 已知问题与风险

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| 1 | 数值未初始化 | 不能做数值断言 | 语义使然 |
| 2 | vLLM 未安装 | 应用层等价验证 | 环境限制 |

### 7. 结论

适用层验证通过，元数据 48/48 一致；无 Triton/硬件级（分配算子固有），注册/框架层为 N/A。

### P800（p800-kunlunxin）复验（2026-10-26）

- 平台呈现：XMLIR 将 XPU 呈现为 CUDA（`device.type == "cuda"`）。
- A1 拦截：按设计不注册（自用/实验路线）。
- 实现路径：torch（不注册）。
- 三层验证：kernel 与应用等价路径全绿；按设计不做 A1 注册。
- 黄金：48/48，0 fail。
- 性能：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0）。
- 绑定细节与平台差异见 [PLATFORM.md](../PLATFORM.md)，合并流程见 [MERGE.md](../MERGE.md)。

### 附录: 复现命令

```bash
cd ops/empty
python3 example.py cambricon
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl torch --device mlu
```

</details>
