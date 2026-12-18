# dropout · 开发

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>Triton（P800 随机分支委托原生）；P800 随机分支委托原生 dropout：Triton Philox 流与 bf16 store 未通过统计… | [cambricon](cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| dtype | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>P800随机分支委托原生dropout，Triton Philox与bf16 store未过统计/复现门禁；当前测试定义bf16/fp16/fp32 | [cambricon](cambricon/cambricon/development.md)<br>测试定义包含bf16/fp16/fp32；具体布局、方向和断言以run(profile)为准 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>当前测试确定性分支(64,128)，随机分支(64,1024)、(8,5000)、(128,5120)、(7,4097)，p=0.1/0.5/0.9；P8… | [cambricon](cambricon/cambricon/development.md)<br>测试定义含(64,128)确定性输入、channels_last与随机统计路径；输出shape保持，布局按分支核对 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>AutogradCUDA（兼容 CUDA；profile dispatch_key=CUDA） | [cambricon](cambricon/cambricon/development.md)<br>AutogradPrivateUse1（兼容 PrivateUse1） | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>暂无独立摘要 | [cambricon](cambricon/cambricon/development.md)<br>暂无独立摘要 | — | — |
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

## 算子开发报告: dropout

> **环境口径**：本报告记录 2026-09-18 的历史交付快照（Python 3.10.20、torch 2.7.1、torch_mlu 1.29.2、Triton 3.2.0）。当前复验环境与平台支持范围以 [软硬件环境版本汇总](../../../docs/environments.md)、[算子目录](../../../ops/README.md) 和当前 `REPORT.md` 为准；报告中的 `PrivateUse1` 结果属于兼容性记录，当前 canonical key 为 `AutogradPrivateUse1`。


| 项 | 值 |
|---|---|
| 算子名称 | `dropout` |
| 实现路线 / 开发级别 | **A1** / **Triton 级**（Philox RNG） |
| 目标设备 | `cambricon`（MLU590-M9） |
| 日期 / 状态 | 2026-09-18 / 定稿 |

> **2026-10-12 维护记录**：`register_a1` 已升级为 `counter + platform` 契约；canonical key 为 `AutogradPrivateUse1`，历史 `PrivateUse1` 结论保留为兼容 key。实现导入已改为包态优先、单算子脚本态 fallback。见 PR #25。

### 1. 环境配置

| 项 | 值 |
|---|---|
| 硬件 | MLU590-M9 ×8，firmware v1.5.0 / CNMON v6.2.29 |
| PyTorch / torch_mlu | 2.7.1+cpu / 1.29.2+torch2.7.1 |
| Triton / FlagGems | 3.2.0+mlu1.7.2 / 5.3.5 |
| dispatch key | `PrivateUse1`；vLLM/transformers 未安装 |

### 2. 算子定义

#### 2.1 语义

`aten::dropout(Tensor input, float p, bool train) -> Tensor`：
- p ∉ [0,1] → RuntimeError；
- train=False 或 p=0 → 返回 input 本身（别名）；
- p=1 → 全零（suggested format）；
- 0<p<1 且 train=True → `out = input * mask/(1-p)`，mask ~ Bernoulli(1-p)。

#### 2.2 参考与判定口径

[reference.py](../reference.py)（原生 `F.dropout`）。**关键**: Triton 的
Philox 流与 PyTorch 原生 dropout 不同，随机分支**不能逐元素比较**：
- 确定性分支（train=False / p=0 / p=1）→ 位级判定；
- 随机分支 → 结构 + 统计判定（值域 {0, x/(1-p)}、drop 比例、seed 可控）。

#### 2.3 数值规格

bf16/fp16/fp32；容差 fp32 1e-5 / fp16,bf16 1e-2；drop 比例容差 0.02。

### 3. 实现说明

[kernel/triton_level.py](../kernel/triton_level.py)：`tl.philox` 计数器 RNG
（镜像 FlagGems），读并推进 `torch.mlu.default_generators` 状态使
`torch.manual_seed` 可控；`_suggest_memory_format` 复刻 ATen layout 决策；
channels_last 直用、非连续回退。**#11** device 上下文；无归约不涉 #15a；
不用 autotune。

| 级别 | 状态 | 位置 |
|---|---|---|
| torch 级 | ✅ | [kernel/torch_level.py](../kernel/torch_level.py) |
| Triton 级 | ✅ | [kernel/triton_level.py](../kernel/triton_level.py) |
| 硬件级 | ⬜ 置空 | [kernel/hardware_level/README.md](../kernel/hardware_level/README.md) |

### 4. 验证结果

| 层级 | 结果 | 明细 |
|---|---|---|
| kernel 层 | ✅ | 确定性 3 分支 + 非法 p；随机 4 shape × 3 dtype × 3 p 结构/统计；最大 drop 偏差 0.0016 |
| 框架层 | ✅ | `aten::dropout@PrivateUse1`，拦截 5 次，随机分支结构验证 |
| 应用层 | ✅ | 子进程命中 1 次（eval 透传），输出逐位一致 |
| 黄金 | ✅ | 189/189（确定性位级 + 随机结构统计） |

### 5. 性能

8192² fp16 p=0.5：

| 实现 | 延迟 | 带宽 |
|---|---|---|
| 自研 Triton | 2.785 ms | 96 GB/s |
| FlagGems `dropout` | 2.960 ms | 90 GB/s |
| torch 级 | 0.563 ms | 476 GB/s |
| reference（原生） | **0.563 ms** | 476 GB/s |

**RNG 受限**：Philox 生成 + 4-unroll 访存的 Triton 实现比原生慢约 5x，
但与 FlagGems 同机制同级（略快 ~6%）。原生使用硬件优化 RNG。

### 6. 已知问题与风险

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| 1 | Triton Philox 比原生 RNG 慢 ~5x | 性能 | 机制限制，FlagGems 同样 |
| 2 | RNG 流与原生不同 | 无法位级对齐随机分支 | 语义允许（dropout 本身随机） |
| 3 | vLLM 未安装 | 应用层等价验证 | 环境限制 |

### 7. 结论与后续

适用层验证通过（C1 等价 torch API），189/189 黄金（确定性位级 + 随机统计），RNG 可由
`torch.manual_seed` 控制。性能受 Philox 限制，比原生慢 ~5x，与
FlagGems 持平。后续: 真实 vLLM 应用层、RNG 向量化/更高 unroll 调优。

### P800（p800-kunlunxin）复验（2026-10-26）

- 平台呈现：XMLIR 将 XPU 呈现为 CUDA（`device.type == "cuda"`）。
- A1 拦截：`AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`）。
- 实现路径：Triton（P800 随机分支委托原生）。
- 三层验证：`python3 example.py p800-kunlunxin` 全绿；op 层拦截 5 次；应用层为等价 torch API 子进程。
- 黄金：189/189，0 fail。
- 性能：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0）。
- 绑定细节与平台差异见 [PLATFORM.md](../PLATFORM.md)，合并流程见 [MERGE.md](../MERGE.md)。

### 附录: 复现命令

```bash
cd ops/dropout
python3 example.py cambricon
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device mlu
python3 script/bench_perf.py --device mlu --impl triton
```

</details>
