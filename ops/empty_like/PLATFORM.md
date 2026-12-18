# empty_like · 平台绑定

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>torch；stride 由 meta 推导，设备无关；P800 直接复用。 | [cambricon](reports/cambricon/cambricon/README.md)<br>A1 · torch | — | — |
| dtype | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义bf16/fp16/fp32；仅说明代码输入范围，逐dtype实测值仍按P800原始报告 | [cambricon](reports/cambricon/cambricon/development.md)<br>测试定义包含bf16/fp16/fp32；具体布局、方向和断言以run(profile)为准 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义(64,1024)、(1,14336)、(8,5000)、(7,4097)；仅说明代码用例范围，P800历史复验未存逐case明细 | [cambricon](reports/cambricon/cambricon/development.md)<br>历史元数据报告覆盖继承self的shape、dtype/device覆盖及preserve/contiguous/channels_last和零元素(0,5) | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>AutogradCUDA（兼容 CUDA；profile dispatch_key=CUDA） | [cambricon](reports/cambricon/cambricon/development.md)<br>AutogradPrivateUse1（兼容 PrivateUse1） | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>分配未初始化张量，不建立对参考输入的数值梯度依赖；只保证元数据 | [cambricon](reports/cambricon/cambricon/development.md)<br>分配契约仅继承元数据，不依赖self的数值；不存在由输出回传至self的数值梯度 | — | — |
| Kernel | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS（50 项） | — | — |
| Op | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；拦截 3 次 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS（3 次） | — | — |
| Framework | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；命中 5917 次，输出逐位一致 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS | — | — |
| 黄金 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>168/168，0 fail | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>168/168 | — | — |
| 精度 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>形状与设备继承、类型覆盖、三种内存格式、独立存储和零元素检查通过。 | — | — |
| 性能 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.empty_like.reference=0.004576 ms（2026-10-26T03:24:44.280733+00:00）；o… | [cambricon](reports/cambricon/cambricon/performance.md)<br>历史基线；ops.empty_like.reference=0.006135 ms（2026-09-23T04:08:23.209796+00:00）；o… | — | — |
| 端到端 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>P800 4.2 真实 vLLM 基线/注入双跑 2026-10-26，输出 token 逐位一致（框架级 README §P800） | [cambricon](reports/cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS | — | — |
| 证据等级 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>C2 | [cambricon](reports/cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](reports/cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [cambricon](reports/cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 平台绑定清单（Platform Binding）— empty_like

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
| 实现路径 | A1 · torch |
| 黄金 | 168/168，0 fail |
| 性能基线 | `perf/baselines/cambricon.json` |

### 3. p800-kunlunxin 绑定

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | torch |
| 黄金 | 168/168，0 fail |
| 性能基线 | `perf/baselines/p800-kunlunxin.json` |

**P800 绑定结论**：stride 由 meta 推导，设备无关；P800 直接复用。

### 4. 新平台接入

按 `MERGE.md` 七步走；`register.py` 的 `_BACKENDS` 加一行，补该平台的
`_DEVICE_PROBE` 与 kernel/实现选择即可。

</details>
