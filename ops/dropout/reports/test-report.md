# dropout · 测试

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>Triton（P800 随机分支委托原生）；P800 随机分支委托原生 dropout：Triton Philox 流与 bf16 store 未通过统计… | [cambricon](cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| Kernel | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Op | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；拦截 5 次 | [cambricon](cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Framework | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/test-report.md)<br>PASS（等价 torch API 子进程） | [cambricon](cambricon/cambricon/test-report.md)<br>PASS | — | — |
| 端到端 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。PASS（等价 torch API 子进程） | [cambricon](cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS | — | — |
| 证据等级 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [cambricon](cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未列入候选包 | [cambricon](cambricon/cambricon/README.md)<br>未列入候选包 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 算子测试报告: dropout

> **环境口径**：本报告记录 2026-09-18 的历史交付快照（Python 3.10.20、torch 2.7.1、torch_mlu 1.29.2、Triton 3.2.0）。当前复验环境与平台支持范围以 [软硬件环境版本汇总](../../../docs/environments.md)、[算子目录](../../../ops/README.md) 和当前 `REPORT.md` 为准；报告中的 `PrivateUse1` 结果属于兼容性记录，当前 canonical key 为 `AutogradPrivateUse1`。


| 项 | 值 |
|---|---|
| 算子 / 路线 / 级别 | `dropout` / A1 / Triton 级（Philox） |
| 目标设备 / 日期 | `cambricon`（MLU590-M9）/ 2026-09-18；2026-10-12 契约复验 |
| 结论 | **通过**（随机分支按统计判定） |

### 1. 测试范围

| 层级 | 覆盖 | 入口 | 结果 |
|---|---|---|---|
| kernel 层 | ✅ | `test/kernel_level.py cambricon` | PASS |
| 框架层 | ✅ | `test/op_level.py cambricon` | PASS |
| 注册契约 | ✅ | PR #25 / `register.py` | `counter` + `platform`；canonical `AutogradPrivateUse1`，兼容 `PrivateUse1`；包态导入优先 |
| 应用层 | ✅（等价） | `test/framework_level.py cambricon` | PASS |
| 黄金 | ✅ | `script/` 两脚本 | 189/189 |
| 性能门禁 | ✅ | `scripts/perf_run.py --pattern ops.dropout` | 可建基线 |

### 2. 环境

`check_env --device cambricon` → OK。

### 3. 精度/正确性结果

| 分支 | 判据 | 结果 |
|---|---|---|
| train=False / p=0 | 返回 input 别名 | ✅ |
| p=1 | 全零 | ✅ |
| p∉[0,1] | 抛错 | ✅ |
| 0<p<1 | 值域 {0, x/(1-p)}、drop 比例、seed 可控 | ✅ 最大 drop 偏差 0.0016 |
| channels_last | 保持内存格式 | ✅ |

黄金 189 组（108 确定性位级 + 81 随机结构统计）全通过。

### 4. 性能结果

8192² fp16 p=0.5: 自研 2.785ms / FlagGems 2.960ms / 原生 0.563ms。
RNG 受限，比原生慢 ~5x，但与 FlagGems 同级。

### 5. 问题与风险

| # | 描述 | 影响 | 状态 |
|---|---|---|---|
| 1 | Philox RNG 慢 | 性能 | 机制限制 |
| 2 | 随机流与原生不可对齐 | 无（dropout 随机） | 已注明 |
| 3 | vLLM 未安装 | 应用层等价验证 | 已注明 |

### 6. 结论

Must 项（适用层验证通过（C1 等价 torch API）、确定性分支位级、随机分支统计合规、seed 可控）**通过**。

### 7. P800（p800-kunlunxin）复验（2026-10-26）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `python3 test/kernel_level.py p800-kunlunxin` | PASS |
| 框架层 | `python3 test/op_level.py p800-kunlunxin` | PASS；拦截 5 次 |
| 应用层 | `python3 test/framework_level.py p800-kunlunxin` | PASS（等价 torch API 子进程） |
| 黄金 | `python3 script/check_accuracy.py --impl triton --device cuda:1` | 189/189，0 fail |
| 性能门禁 | `python3 scripts/perf_compare.py --device p800-kunlunxin` | OK |

结论：P800 复验 **通过**。P800 随机分支委托原生 dropout：Triton Philox 流与 bf16 store 未通过统计/复现门禁；channels_last 布局已还原。

</details>
