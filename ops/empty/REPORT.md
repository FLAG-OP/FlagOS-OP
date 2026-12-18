# empty · 交付总结

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>torch（不注册）；不注册以避免与 empty_strided 递归；P800 仅 kernel/应用等价验证。 | [cambricon](reports/cambricon/cambricon/README.md)<br>experimental · torch | — | — |
| dtype | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义bf16/fp16/fp32；仅说明代码输入范围，逐dtype实测值仍按P800原始报告 | [cambricon](reports/cambricon/cambricon/development.md)<br>测试定义包含bf16/fp16/fp32；具体布局、方向和断言以run(profile)为准 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义(64,1024)、(1,14336)、(8,5000)、(7,4097)；仅说明代码用例范围，P800历史复验未存逐case明细 | [cambricon](reports/cambricon/cambricon/development.md)<br>契约按size分配未初始化张量；历史元数据报告覆盖多shape、stride及零元素(0,5)，不比较未初始化值 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>按设计不注册，避免分配递归 | [cambricon](reports/cambricon/cambricon/development.md)<br>按设计不注册，避免分配递归 | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>分配未初始化张量，不消费输入数值且没有待验证的输入梯度；仅保证元数据 | [cambricon](reports/cambricon/cambricon/development.md)<br>未初始化分配契约，无输入数值依赖和对应反向算子；仅验元数据，不比较随机内存值 | — | — |
| Kernel | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS（15 项） | — | — |
| Op | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；按设计不注册；历史脚本结果，不提升当前 C0 证据等级 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>按设计不注册；历史脚本结果，不提升当前 C0 证据等级 | — | — |
| Framework | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS（等价 torch API 子进程）；历史脚本结果，不提升当前 C0 证据等级 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS；历史脚本结果，不提升当前 C0 证据等级 | — | — |
| 黄金 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>48/48，0 fail | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>48/48 | — | — |
| 精度 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>多种 shape、dtype、设备与 stride 检查通过，覆盖零元素张量。 | — | — |
| 性能 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.empty.reference=0.004582 ms（2026-10-26T03:24:26.687828+00:00）；ops.em… | [cambricon](reports/cambricon/cambricon/performance.md)<br>历史基线；ops.empty.reference=0.00945 ms（2026-09-23T04:07:34.151566+00:00）；ops.emp… | — | — |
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

## 算子总体报告: empty

| 项 | 值 |
|---|---|
| 算子名称 | `empty`（分配/元数据类） |
| 语义 | [reference.py](reference.py)：分配 size 形状的未初始化张量，只保证元数据 |
| 硬件平台 | **2 个**：Cambricon MLU590（profile `cambricon`，torch_mlu；register 契约保留，但该算子不可 A1 注册）· p800-kunlunxin（P800 / XMLIR；按设计不注册） |
| 目标设备 / 路线 | `cambricon`（MLU590-M9）/ `p800-kunlunxin`（P800）/ **自用/实验** |
| 日期 / 状态 | 2026-09-18 定稿 / 2026-10-12 注册契约同步 / 2026-10-22 P800 交付 / 2026-10-26 复验 |

### p800-kunlunxin 接入（2026-10-22 交付 / 2026-10-26 复验）

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | 按设计不注册（route=自用/实验） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | torch（不注册） |
| 三层验证 | kernel/应用等价全绿；按设计不注册（op 层拦截 0 次） |
| 黄金 | 48/48，0 fail |
| 性能门禁 | 空闲 P800 两轮复测：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0） |

| 性能用例 | 延迟 (ms) |
|---|---:|
| reference | 0.0046 |
| torch | 0.0055 |

**P800 绑定结论**：reference 0.0046 ms / torch 0.0055 ms；分配元数据，按设计不注册以避免与 empty_strided 递归。

### 实现矩阵（三级）

| 开发级别 | 文件 | 状态 |
|---|---|---|
| torch 级 | [kernel/torch_level.py](kernel/torch_level.py) | ✅ meta 推 stride + empty_strided |
| Triton 级 | — | ⬜ 不适用（无数值/设备码） |
| 硬件级 | — | ⬜ 不适用 |

### 验证矩阵（三层）

| 层级 | 入口 | 结果 |
|---|---|---|
| 一键验证 | `python3 example.py cambricon` | ✅（适用层） |
| kernel 层 | `test/kernel_level.py` | ✅ 15 项元数据检查 |
| 框架层 | `test/op_level.py` | N/A（按设计不注册） |
| 应用层 | `test/framework_level.py` | ✅ |
| 黄金 | `script/` | ✅ 48/48（元数据） |
| 性能 | 采样 | ✅ 0.0107ms @8192² fp32 |

### 2026-10-12 注册契约同步

- `register_a1` 已对齐 `counter` / `platform` 签名。
- 该算子保持 `NotImplementedError`，不强行做 A1 注册。
- PR #25 聚合复验覆盖 MLU 基础算子契约与代表性真实 vLLM A1 注入；本算子目录的应用层仍是等价 torch API，不能据此宣称本算子已由真实 vLLM 单独消费。

### 结论

适用层验证通过；因是分配算子，黄金只判定元数据（无数值），注册/框架层为 N/A，哨兵 n/a。

### 交付物

[reports/development.md](reports/development.md) · [reports/test-report.md](reports/test-report.md) ·
[reports/accuracy.md](reports/accuracy.md) · [reports/performance.md](reports/performance.md)

</details>
