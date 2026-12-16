# contiguous · 开发

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>Triton；转置路径在 P800 较慢（约 60.2 ms / 8.9 GB/s），正确性无损；后续可针对 XMLIR 重调 2D swizzle。 | [cambricon](cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| dtype | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义bf16/fp16/fp32；仅说明代码输入范围，逐dtype实测值仍按P800原始报告 | [cambricon](cambricon/cambricon/development.md)<br>历史测试表列出 fp32, fp16, bf16；具体方向、布局和容差见定位章节，不外推所有输入 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>当前测试含转置(1,14336)、(8,5000)、(128,5120)、(7,4097)及非dense视图；P800历史表仅记PASS | [cambricon](cambricon/cambricon/development.md)<br>历史报告覆盖连续、transpose、permute、slice、expand；连续返回self，非连续分配新存储 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>AutogradCUDA（兼容 CUDA；profile dispatch_key=CUDA） | [cambricon](cambricon/cambricon/development.md)<br>AutogradPrivateUse1（兼容 PrivateUse1） | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/development.md)<br>暂无独立摘要 | [cambricon](cambricon/cambricon/development.md)<br>暂无独立摘要 | — | — |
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

## 算子开发报告: contiguous

> **环境口径**：本报告记录 2026-09-18 的历史交付快照（Python 3.10.20、torch 2.7.1、torch_mlu 1.29.2、Triton 3.2.0）。当前复验环境与平台支持范围以 [软硬件环境版本汇总](../../../docs/environments.md)、[算子目录](../../../ops/README.md) 和当前 `REPORT.md` 为准；报告中的 `PrivateUse1` 结果属于兼容性记录，当前 canonical key 为 `AutogradPrivateUse1`。


| 项 | 值 |
|---|---|
| 算子名称 | `contiguous` |
| 实现路线 / 开发级别 | **A1** / **Triton 级**（+ torch 级对照） |
| 目标设备 | `cambricon`（MLU590-M9） |
| 日期 / 状态 | 2026-09-18 / 定稿 |

> **2026-10-12 维护记录**：`register_a1` 已升级为 `counter + platform` 契约；canonical key 为 `AutogradPrivateUse1`，历史 `PrivateUse1` 结论保留为兼容 key。实现导入已改为包态优先、单算子脚本态 fallback。见 PR #25。

### 1. 环境配置

| 项 | 值 |
|---|---|
| 硬件 | MLU590-M9 ×8（98304 MiB/卡），firmware v1.5.0 / CNMON v6.2.29 |
| PyTorch / torch_mlu | 2.7.1+cpu / 1.29.2+torch2.7.1 |
| Triton / FlagGems | 3.2.0+mlu1.7.2 / 5.3.5 |
| dispatch key | `PrivateUse1`；vLLM/transformers 未安装 |

`check_env --device cambricon` → OK。

### 2. 算子定义

#### 2.1 语义

`aten::contiguous(Tensor self, *, MemoryFormat memory_format=contiguous_format) -> Tensor`：
返回在 memory_format 下连续的张量；**已连续则返回 self 本身（别名）**，
否则分配新张量搬运。本次 Triton 路径覆盖 `contiguous_format`，其余
memory_format（channels_last 等）回退原生。

#### 2.2 参考与接口

[reference.py](../reference.py)（原生 `.contiguous`）；Triton 级
`contiguous_triton(inp, memory_format)`。

#### 2.3 数值规格

bf16/fp16/fp32；纯搬运无算术，位级一致；容差 fp32 1e-5 / fp16,bf16 1e-2。

### 3. 实现说明

[kernel/triton_level.py](../kernel/triton_level.py)：

- 别名快路径 `is_contiguous(memory_format)` → 返回 self。
- 非连续侧 `_collapse` 后 rank 1–4 strided kernel。
- **转置型 2D 加速**: 端口自 `copy_r3` 的 `_contig_2d_swiz` 分块 kernel
  （src/dst 最内维都连续 → burst 访问）。加之前 8192² 转置拷贝
  24.7ms（21 GB/s，逐元素 gather），加之后 **0.30ms（1762 GB/s）**，
  提升约 80x。
- **#11** device 上下文；无归约不涉 #15a；不用 autotune。

| 级别 | 状态 | 位置 |
|---|---|---|
| torch 级 | ✅ | [kernel/torch_level.py](../kernel/torch_level.py) |
| Triton 级 | ✅ | [kernel/triton_level.py](../kernel/triton_level.py) |
| 硬件级 | ⬜ 置空 | [kernel/hardware_level/README.md](../kernel/hardware_level/README.md) |

### 4. 验证结果

| 层级 | 结果 | 明细 |
|---|---|---|
| kernel 层 | ✅ | 别名快路径 + 4 视图 + 2D 非整倍数；最差 err 0；哨兵 ✓ |
| 框架层 | ✅ | `aten::contiguous@PrivateUse1`，拦截 5 次，别名/回退正确 |
| 应用层 | ✅ | 子进程命中 1 次，输出逐位一致 |
| 黄金 | ✅ | 114/114（contig + view 两种 layout） |

### 5. 性能

8192² fp32 转置→连续：

| 实现 | 延迟 | 带宽 |
|---|---|---|
| 自研 Triton（swiz 后） | 0.305 ms | 1762 GB/s |
| torch 级 | 0.254 ms | 2112 GB/s |
| reference（原生） | **0.254 ms** | 2116 GB/s |

自研较原生慢约 20%（分块 swiz vs 厂商优化拷贝）。

### 6. 已知问题与风险

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| 1 | rank≥3 非连续仍走逐元素 gather | 慢 | 待扩展 swiz 到更高 rank |
| 2 | channels_last 等走原生回退 | 无自研覆盖 | 已知 |
| 3 | vLLM 未安装 | 应用层等价验证 | 环境限制 |

### 7. 结论与后续

适用层验证通过（C1 等价 torch API），114/114 黄金，别名语义正确，转置性能经 swiz 修复后接近原生。
后续: 高 rank 分块、channels_last 自研、真实 vLLM 应用层。

### P800（p800-kunlunxin）复验（2026-10-26）

- 平台呈现：XMLIR 将 XPU 呈现为 CUDA（`device.type == "cuda"`）。
- A1 拦截：`AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`）。
- 实现路径：Triton。
- 三层验证：`python3 example.py p800-kunlunxin` 全绿；op 层拦截 5 次；应用层为等价 torch API 子进程。
- 应用层 C2：中央真实 vLLM 0.13.0 + vllm_fl 0.1.0 + Qwen2.5-0.5B-Instruct 命中 2208 次，输出 token ids 逐位一致（`USE_FLAGGEMS=0`）。
- 黄金：114/114，0 fail。
- 性能：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0）。
- 绑定细节与平台差异见 [PLATFORM.md](../PLATFORM.md)，合并流程见 [MERGE.md](../MERGE.md)。
### 附录: 复现命令

```bash
cd ops/contiguous
python3 example.py cambricon
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device mlu
python3 script/bench_perf.py --device mlu --impl triton
```

</details>
