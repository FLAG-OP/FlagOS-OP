# contiguous · 测试

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>Triton；转置路径在 P800 较慢（约 60.2 ms / 8.9 GB/s），正确性无损；后续可针对 XMLIR 重调 2D swizzle。 | [cambricon](cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| Kernel | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Op | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；拦截 5 次 | [cambricon](cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Framework | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；命中 2208 次，输出逐位一致 | [cambricon](cambricon/cambricon/test-report.md)<br>PASS | — | — |
| 端到端 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>P800 4.2 真实 vLLM 基线/注入双跑 2026-10-26，输出 token 逐位一致（框架级 README §P800） | [cambricon](cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS | — | — |
| 证据等级 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C2 | [cambricon](cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [cambricon](cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 算子测试报告: contiguous

> **环境口径**：本报告记录 2026-09-18 的历史交付快照（Python 3.10.20、torch 2.7.1、torch_mlu 1.29.2、Triton 3.2.0）。当前复验环境与平台支持范围以 [软硬件环境版本汇总](../../../docs/environments.md)、[算子目录](../../../ops/README.md) 和当前 `REPORT.md` 为准；报告中的 `PrivateUse1` 结果属于兼容性记录，当前 canonical key 为 `AutogradPrivateUse1`。


| 项 | 值 |
|---|---|
| 算子 / 路线 / 级别 | `contiguous` / A1 / Triton 级 |
| 目标设备 / 日期 | `cambricon`（MLU590-M9）/ 2026-09-18；2026-10-12 契约复验 |
| 结论 | **通过** |

### 1. 测试范围

| 层级 | 覆盖 | 入口 | 结果 |
|---|---|---|---|
| kernel 层 | ✅ | `test/kernel_level.py cambricon` | PASS |
| 框架层 | ✅ | `test/op_level.py cambricon` | PASS |
| 注册契约 | ✅ | PR #25 / `register.py` | `counter` + `platform`；canonical `AutogradPrivateUse1`，兼容 `PrivateUse1`；包态导入优先 |
| 应用层 | ✅（等价） | `test/framework_level.py cambricon` | PASS |
| 黄金回归 | ✅ | `script/` 两脚本 | 114/114 |
| 性能门禁 | ✅ | `scripts/perf_run.py --pattern ops.contiguous` | 可建基线 |

### 2. 环境

`check_env --device cambricon` → OK。

### 3. 精度结果

| 输入布局 | dtype | max err | 连续性 | 别名 | 判定 |
|---|---|---|---|---|---|
| 连续 | fp32/fp16/bf16 | 0 | ✅ | ✅ 返回 self | ✅ |
| transpose/permute/slice/expand | fp32/fp16/bf16 | 0 | ✅ | 新存储 | ✅ |

黄金 114 组（contig + view 两种 layout，含非整倍数/特殊用例）全通过。
哨兵: 确定性 ✅ 敏感 ✅。

### 4. 性能结果

8192² fp32 转置→连续: 自研 0.305ms / 原生 0.254ms（慢 ~20%）。
修复前自研为 24.7ms（逐元素 gather），加 2D swiz 分块后提升 ~80x。

### 5. 问题与风险

| # | 描述 | 影响 | 状态 |
|---|---|---|---|
| 1 | rank≥3 未分块 | 较慢 | 待优化 |
| 2 | vLLM 未安装 | 应用层等价验证 | 已注明 |

### 6. 结论

Must 项（适用层验证通过（C1 等价 torch API）、黄金、别名/连续性正确）**通过**。

### 7. P800（p800-kunlunxin）复验（2026-10-26）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `python3 test/kernel_level.py p800-kunlunxin` | PASS |
| 框架层 | `python3 test/op_level.py p800-kunlunxin` | PASS；拦截 5 次 |
| 应用层 | `python3 test/framework_level.py p800-kunlunxin` | PASS（等价 torch API 子进程） |
| 应用层 C2 | `tests/framework_level/test_a1_aten_ops.py`（真实 vLLM） | PASS；命中 2208 次，输出逐位一致 |
| 黄金 | `python3 script/check_accuracy.py --impl triton --device cuda:1` | 114/114，0 fail |
| 性能门禁 | `python3 scripts/perf_compare.py --device p800-kunlunxin` | OK |

结论：P800 复验 **通过**。连续性用例与原生持平；转置路径在 P800 较慢（60.2 ms / 8.9 GB/s），正确性无损，后续可按 XMLIR 重调 2D swizzle。

</details>
