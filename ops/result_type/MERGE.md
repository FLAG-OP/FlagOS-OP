# result_type · 多平台合入

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>torch（不注册）；P800 无 fp64，float64 黄金用例按设备能力 skip（7 pass / 0 fail / 1 skip）。 | [cambricon](reports/cambricon/cambricon/README.md)<br>experimental · torch | — | — |
| dtype | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前代码列bf16/fp16/fp32/fp64/int8/int32/int64/bool；历史P800明确无fp64并跳过对应黄金用例，不把代码枚举当… | [cambricon](reports/cambricon/cambricon/development.md)<br>测试定义为bf16/fp16/fp32/fp64/int8/int32/int64/bool共8 dtype的64对提升矩阵 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义两输入均为(2,)的类型提升矩阵；输出是dtype元数据，形状不参与数值输出；不把代码矩阵当作P800实测明细 | [cambricon](reports/cambricon/cambricon/development.md)<br>契约只返回公共dtype；测试定义为两输入shape=(2,)的8×8类型提升矩阵，不据此外推所有标量重载 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>纯 dtype 函数，不可 A1 注册 | [cambricon](reports/cambricon/cambricon/development.md)<br>纯 dtype 函数，不可 A1 注册 | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>输出ScalarType元数据，不产生Tensor反向图，梯度不适用 | [cambricon](reports/cambricon/cambricon/development.md)<br>纯dtype元数据契约，无数值tensor输出与梯度，反向数值测试不适用 | — | — |
| Kernel | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS（64 项） | — | — |
| Op | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；按设计不注册；历史脚本结果，不提升当前 C0 证据等级 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>result_type 为纯函数，不可 A1 注册；历史脚本结果，不提升当前 C0 证据等级 | — | — |
| Framework | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS（等价 torch API 子进程）；历史脚本结果，不提升当前 C0 证据等级 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS；历史脚本结果，不提升当前 C0 证据等级 | — | — |
| 黄金 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>7/7（1 skip），0 fail | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>8/8 | — | — |
| 精度 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>判定：公共 dtype 相等。覆盖：8 dtype × 8 dtype 提升矩阵。 | — | — |
| 性能 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.result_type.reference=0.000429 ms（2026-10-26T03:25:54.006679+00:00）；… | [cambricon](reports/cambricon/cambricon/performance.md)<br>历史基线；ops.result_type.reference=0.001207 ms（2026-09-23T04:13:23.374991+00:00）；… | — | — |
| 端到端 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>P800历史复验应用层等价torch API子进程PASS；按设计不注册，属直接应用消费，不声明A1注入命中或真实引擎 | [cambricon](reports/cambricon/cambricon/e2e.md)<br>当前交付停在C0；framework脚本只有原生前向，未归因消费仓库目标实现，无基线/实现对拍，不能形成C1 | — | — |
| 证据等级 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>C0 | [cambricon](reports/cambricon/cambricon/e2e.md)<br>C0 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](reports/cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未列入候选包 | [cambricon](reports/cambricon/cambricon/README.md)<br>未列入候选包 | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 多平台合并流程（MERGE）— result_type

> 新平台实现合入本目录的固定流程。核心原则：**黄金 / 测试 / 注册链复用，
> 只写设备相关分支**。

### 七步流程

1. **黄金复用**：`goldendata/` 平台无关（CPU 生成），新平台直接跑
   `script/check_accuracy.py`——不过黄金不谈合并。
2. **实现本体**：Triton 级补 `kernel/triton_level.py` 的设备分支；
   torch 级复用 `kernel/torch_level.py`。
3. **注册选择器**：`register.py` 的 `_BACKENDS` 增加平台名与
   dispatch key 映射（P800：`AutogradCUDA` / `CUDA`）。
4. **设备探测**：`_DEVICE_PROBE` 增加 P800 分支
   （`torch_xmlir` + `torch.cuda.is_available()`）。
5. **三层验证**：`python3 example.py p800-kunlunxin` 一键。
6. **黄金与性能**：跑 `script/check_accuracy.py` 与
   `scripts/perf_run.py --device p800-kunlunxin --update-baseline`。
7. **文档同步**：`PLATFORM.md` / `MERGE.md`、`ops/catalog.yaml`、
   `ops/README.md`、`REPORT.md` 平台列。

### 验证矩阵（result_type / p800-kunlunxin）

| 层 | 命令 | 结果 |
|---|---|---|
| kernel | `python3 test/kernel_level.py p800-kunlunxin` | PASS |
| op | `python3 test/op_level.py p800-kunlunxin` | PASS |
| 应用 | `python3 example.py p800-kunlunxin` | 三层全绿 |
| 黄金 | `python3 script/check_accuracy.py --impl torch --device cuda:1` | 7/7（1 skip），0 fail |
| 性能 | `python3 scripts/perf_run.py --device p800-kunlunxin --pattern "ops.result_type." --update-baseline` | `perf_compare` OK |

### 平台差异与兜底

- P800 无 fp64，float64 黄金用例按设备能力 skip（7 pass / 0 fail / 1 skip）。

</details>
