# detach_ · 平台绑定

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>torch（不注册）；按设计不可 A1 注册（autograd key 语义），P800 仅 kernel/应用等价验证。 | [cambricon](reports/cambricon/cambricon/README.md)<br>experimental · torch | — | — |
| dtype | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义bf16/fp16/fp32；仅说明代码输入范围，逐dtype实测值仍按P800原始报告 | [cambricon](reports/cambricon/cambricon/development.md)<br>测试定义包含bf16/fp16/fp32；具体布局、方向和断言以run(profile)为准 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义(64,1024)、(1,14336)、(8,5000)、(7,4097)；仅说明代码用例范围，P800历史复验未存逐case明细 | [cambricon](reports/cambricon/cambricon/development.md)<br>历史报告覆盖4种shape×3 dtype×requires_grad True/False，要求原地返回self、存储不变 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>非 backend dispatch，不可 A1 注册 | [cambricon](reports/cambricon/cambricon/development.md)<br>非 backend dispatch，不可 A1 注册 | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>契约原地清除梯度状态；当前测试检查requires_grad=False，按设计不做A1注册，不声明注册反向链路 | [cambricon](reports/cambricon/cambricon/development.md)<br>契约原地断开autograd；历史报告检查requires_grad=False和存储不变，不声明数值反向 | — | — |
| Kernel | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS（24 项） | — | — |
| Op | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；按设计不注册；历史脚本结果，不提升当前 C0 证据等级 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>detach_ 非 backend dispatch，不可 A1 注册；历史脚本结果，不提升当前 C0 证据等级 | — | — |
| Framework | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS（等价 torch API 子进程）；历史脚本结果，不提升当前 C0 证据等级 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS；历史脚本结果，不提升当前 C0 证据等级 | — | — |
| 黄金 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>36/36，0 fail | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>36/36 | — | — |
| 精度 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>判定：原地返回 self + requires_grad=False + 存储不变。覆盖：4 shape × 3 dtype × {requires_gr… | — | — |
| 性能 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.detach_.reference=0.000443 ms（2026-10-26T03:23:45.538718+00:00）；ops.… | [cambricon](reports/cambricon/cambricon/performance.md)<br>历史基线；ops.detach_.reference=0.001161 ms（2026-09-23T04:10:55.228290+00:00）；ops.… | — | — |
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

## 平台绑定清单（Platform Binding）— detach_

> 当前交付包含两个平台：**cambricon**（MLU590）与 **p800-kunlunxin**（昆仑芯 P800 / XMLIR）。
> 本文件记录不可凭直觉搬运的绑定结论；跨平台移植时逐项重验。

### 1. 可直接复用（平台无关）

| 内容 | 位置 |
|---|---|
| 语义参考 | `reference.py` |
| 黄金规格与数据 | `goldendata/`（CPU 生成，天然跨平台） |
| 三层测试与性能脚本 | `test/`、`script/` |
| A1 注册选择器 | `register.py`（`_BACKENDS` + `_DEVICE_PROBE`） |

### 2. cambricon（MLU590）绑定

| 项 | 结论 |
|---|---|
| A1 拦截 key | `AutogradPrivateUse1`（兼容 `PrivateUse1`） |
| 设备探测 | `import torch_mlu` + `torch.mlu.is_available()` |
| 实现路径 | experimental · torch |
| 黄金 | 36/36，0 fail |
| 性能基线 | `perf/baselines/cambricon.json` |

### 3. p800-kunlunxin 绑定

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | torch（不注册） |
| 黄金 | 36/36，0 fail |
| 性能基线 | `perf/baselines/p800-kunlunxin.json` |

**P800 绑定结论**：按设计不可 A1 注册（autograd key 语义），P800 仅 kernel/应用等价验证。

### 4. 新平台接入

按 `MERGE.md` 七步走；`register.py` 的 `_BACKENDS` 加一行，补该平台的
`_DEVICE_PROBE` 与 kernel/实现选择即可。

</details>
