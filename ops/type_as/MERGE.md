# type_as · 多平台合入

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>Triton；目标 bf16 在 P800 走原生 type_as 兜底：fp16→bf16 store 实测 misaligned，fp32→bf16… | [cambricon](reports/cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| dtype | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>P800目标bf16走原生type_as，fp16→bf16 store曾misaligned、fp32→bf16有舍入差；其余dtype走Triton | [cambricon](reports/cambricon/cambricon/development.md)<br>历史测试表列出 float32, float16, bfloat16；具体方向、布局和容差见定位章节，不外推所有输入 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前测试定义(64,1024)、(1,14336)、(8,5000)、(128,5120)、(7,4097)的三dtype源/目标组合；仅说明代码范围，非… | [cambricon](reports/cambricon/cambricon/development.md)<br>历史报告覆盖14336/5000/5120/4097非整倍数维及转置、permute、步长、expand、channels_last，stride与原生一致 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>AutogradCUDA（兼容 CUDA；profile dispatch_key=CUDA） | [cambricon](reports/cambricon/cambricon/development.md)<br>AutogradPrivateUse1（兼容 PrivateUse1） | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/development.md)<br>暂无独立摘要 | — | — |
| Kernel | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Op | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；拦截 8 次 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Framework | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS（等价 torch API 子进程） | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS（vLLM 未安装） | — | — |
| 黄金 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>111/111，0 fail | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>111/111 | — | — |
| 精度 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>FP32、FP16、BF16 对照原生和 FlagGems to_copy 的最大误差均为 0，111 组黄金通过。 | — | — |
| 性能 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.type_as.reference=0.21327 ms（2026-10-26T03:26:17.529304+00:00）；ops.t… | [cambricon](reports/cambricon/cambricon/performance.md)<br>历史基线；ops.type_as.reference=0.183849 ms（2026-09-23T04:01:42.526917+00:00）；ops.… | — | — |
| 端到端 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。PASS（等价 torch API 子进程） | [cambricon](reports/cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS（vLLM 未安装） | — | — |
| 证据等级 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [cambricon](reports/cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](reports/cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [cambricon](reports/cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 多平台合并流程（MERGE）— type_as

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

### 验证矩阵（type_as / p800-kunlunxin）

| 层 | 命令 | 结果 |
|---|---|---|
| kernel | `python3 test/kernel_level.py p800-kunlunxin` | PASS |
| op | `python3 test/op_level.py p800-kunlunxin` | PASS |
| 应用 | `python3 example.py p800-kunlunxin` | 三层全绿 |
| 黄金 | `python3 script/check_accuracy.py --impl triton --device cuda:1` | 111/111，0 fail |
| 性能 | `python3 scripts/perf_run.py --device p800-kunlunxin --pattern "ops.type_as." --update-baseline` | `perf_compare` OK |

### 平台差异与兜底

- 目标 bf16 在 P800 走原生 type_as 兜底：fp16→bf16 store 实测 misaligned，fp32→bf16 有舍入偏差；其余 dtype 走 Triton。

</details>
