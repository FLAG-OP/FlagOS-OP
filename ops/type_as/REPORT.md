# type_as · 交付总结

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

## 算子总体报告: type_as

| 项 | 值 |
|---|---|
| 算子名称 | `type_as`（`self` cast 到 `other.dtype`，留在 `self.device`） |
| 语义 | [reference.py](reference.py)（CPU 原生 `.to`，位级判卷标准） |
| 硬件平台 | **2 个**：Cambricon MLU590（profile `cambricon`，torch_mlu；A1 canonical `AutogradPrivateUse1`，兼容 `PrivateUse1`）· p800-kunlunxin（P800 / XMLIR；A1 canonical `AutogradCUDA`，兼容 `CUDA`） |
| 目标设备 / 路线 | `cambricon`（MLU590-M9）/ `p800-kunlunxin`（P800）/ **A1** |
| 日期 / 状态 | 2026-09-18 定稿 / 2026-10-12 注册契约同步 / 2026-10-22 P800 交付 / 2026-10-26 复验 |

### p800-kunlunxin 接入（2026-10-22 交付 / 2026-10-26 复验）

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | Triton（P800 目标 bf16 委托原生） |
| 三层验证 | `python3 example.py p800-kunlunxin` 全绿；op 层拦截 8 次 |
| 黄金 | 111/111，0 fail |
| 性能门禁 | 空闲 P800 两轮复测：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0） |

| 性能用例 | 延迟 (ms) |
|---|---:|
| reference | 0.213 |
| torch | 0.213 |
| triton | 0.516 |

**P800 绑定结论**：自研 Triton 0.516 ms / 原生 0.213 ms（约 0.41x）；目标 bf16 走原生兜底，fp16→fp32 的 Triton cast 在 P800 上仍慢于原生，后续可调 vector width。

### 实现矩阵（三级）

| 开发级别 | 文件 | 状态 | 备注 |
|---|---|---|---|
| torch 级 | [kernel/torch_level.py](kernel/torch_level.py) | ✅ | ATen `.to`（原生对照） |
| Triton 级 | [kernel/triton_level.py](kernel/triton_level.py) | ✅ | 自研 strided cast，含 #11 device 上下文 |
| 硬件级 | [kernel/hardware_level/](kernel/hardware_level/README.md) | ⬜ 置空 | 本机无同语义厂商 cast 原语 |

### 验证矩阵（三层）

| 层级 | 入口 | 结果 | 详细报告 |
|---|---|---|---|
| 一键三层 | `python3 example.py cambricon` | ✅ | — |
| kernel 层 | `python3 test/kernel_level.py cambricon` | ✅ | [reports/accuracy.md](reports/accuracy.md) |
| 框架层 | `python3 test/op_level.py cambricon` | ✅ | — |
| 应用层 | `python3 test/framework_level.py cambricon` | ✅（等价 torch API，vLLM 未安装） | — |
| 黄金回归 | `script/gen_golden.py` + `check_accuracy.py` | ✅ 111/111 | [goldendata/](goldendata/README.md) |
| 性能 | `scripts/perf_run.py` / 基线门禁 | ✅ | [reports/performance.md](reports/performance.md) |

### 2026-10-12 注册契约同步

- `register_a1` 支持 `counter["n"]` 拦截计数与显式 `platform`。
- canonical key 为 `AutogradPrivateUse1`，`PrivateUse1` 作为旧 profile /
  单算子脚本态兼容 key。
- `type_as` 的实现导入为包态优先、脚本态 fallback，包入口使用
  `from ops.type_as import register_a1`。
- PR #25 聚合复验覆盖 MLU 基础算子契约与代表性真实 vLLM A1 注入；本算子目录的应用层仍是等价 torch API，不能据此宣称本算子已由真实 vLLM 单独消费。

### 关键数字

| 指标 | 自研 Triton | 原生 ATen | FlagGems `to_copy` |
|---|---|---|---|
| 精度（111 组黄金） | **0**（位级一致） | 0 | 0（抽样） |
| 8192² fp16→fp32 延迟 | 0.190 ms | **0.175 ms** | 0.317 ms |
| 哨兵 | 确定性 ✅ 敏感 ✅ | — | — |
| 应用层命中 / 输出一致 | 1 次 / 逐位一致 | — | — |

### 结论与遗留

适用层验证通过（C1 等价 torch API）、黄金 111/111、精度位级一致；性能比原生慢约 9%，但比
FlagGems `to_copy` 快约 40%。遗留: 真实 vLLM 应用层（环境未装）、
连续 cast 性能优化、非 dense 窄→宽的两阶段 kernel（当前用
`out.copy_` 兜底，见 [reports/development.md](reports/development.md) §6/§7）。

### 交付物清单

| 交付物 | 位置 |
|---|---|
| 开发报告（7 章） | [reports/development.md](reports/development.md) |
| 测试报告（范围矩阵） | [reports/test-report.md](reports/test-report.md) |
| 精度分册 | [reports/accuracy.md](reports/accuracy.md) |
| 性能分册 | [reports/performance.md](reports/performance.md) |

</details>
