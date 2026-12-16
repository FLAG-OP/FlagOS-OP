# embedding · 性能

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>CANN index_select 行采集委托；Triton gather 为开发探针路径<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>C2 引擎前向调用原生 index_select，独立于 Triton gather 探针路径 | [thead-ppu](thead/thead-ppu/README.md)<br>原生 index_select 与 embedding_backward 委托<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>原生 index_select 与 embedding_backward 委托 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>原生 row-gather 与反向补偿<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>原生 row-gather 与反向补偿 | [cambricon](cambricon/cambricon/README.md)<br>原生 index_select 与 embedding_backward 委托 | — | — |
| 性能 | [ascend910](ascend/ascend910/performance.md)<br>fp16 small_1k_d128：ours 0.0813 ms，native 0.0805 ms；含完成守卫，非全形状提速声明<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/performance.md)<br>生成墙钟中位数 baseline0.2271s/inject0.2143s，比0.9436；warmup1+repeats5。模型级同链门禁，不能视为算子… | [thead-ppu](thead/thead-ppu/performance.md)<br>fp16 small_1k_d128：ours 0.0286 ms，native 0.0239 ms；含完成守卫，非全形状提速声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/performance.md)<br>历史双跑全流程 elapsed_s baseline 40.778 / injected 41.277；包括引擎初始化，缺重复采样，不作为算子延迟或加速比。 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/performance.md)<br>fp16 small_1k_d128：ours 0.068 ms，native 0.0358 ms；含完成守卫，非全形状提速声明<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/performance.md)<br>共享vLLM双跑 baseline22.9891秒、注入26.5759秒；两算子联合注入，不能归因为embedding单算子性能 | [cambricon](cambricon/cambricon/performance.md)<br>fp16 small_1k_d128：ours 0.0681 ms，native 0.0445 ms；含完成守卫，非全形状提速声明 | — | — |
| 端到端 | [ascend910](ascend/ascend910/e2e.md)<br>2026-09-30 历史 nn.Embedding+TokenMLP 最小消费者，logits diff=0、top1=1.0、续写一致率1.0；无本环…<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-10-31真实引擎双跑，correctness48/measured40次消费，6/6 prompt token一致；任务 38 已按单请求范围… | [thead-ppu](thead/thead-ppu/e2e.md)<br>最小消费者范围。✅ 拦截 8 次；logits diff=0.000e+00；greedy 1.00；两级梯度 diff=0（flag_gems 缺证,…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-10-28 tiny-Llama EngineCore 记录命中 10 次，8个生成 token 与同路径基线逐位一致；原件未拆分预热和生成窗计数。 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>nn.Embedding+MLP 最小消费者基线/注入对照，logits与梯度差0，贪心一致率1.00；不含本栈真实引擎<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>真实 vLLM 双跑 2026-10-29（random-qwen3-tiny），输出逐位一致，embedding 命中 19 | [cambricon](cambricon/cambricon/e2e.md)<br>历史mini-decoder最小消费者，注入8次，logits与两级梯度diff=0，greedy=1.00；非真实引擎，未证明当前安装候选栈 | — | — |
| 证据等级 | [ascend910](ascend/ascend910/e2e.md)<br>C1<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C2 | [cambricon](cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | [ascend910](ascend/ascend910/README.md)<br>未声明<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | [ascend910](ascend/ascend910/README.md)<br>候选实测，尚未批准<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>安装候选 ascend910 的补充证据 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | [cambricon](cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 性能报告: embedding

### 1. 配置

| 项 | 值 |
|---|---|
| 日期 | 2026-09-24（thead-ppu 补测 2026-10-23） |
| 设备 | p800-kunlunxin / `cuda:1`（§2）；cambricon MLU590 / `mlu:0`（§3）；thead-ppu PPU-ZW810E / `cuda:6`（§5） |
| dtype | FP16 |
| 计时口径 | 每次读取一个输出元素，强制 XMLIR kernel 完成 |
| operator benchmark | `script/bench_perf.py` |
| perf gate | `scripts/perf_run.py` / `scripts/perf_compare.py` |
| dispatch benchmark | `script/bench_dispatch.py` |

### 2. 结果

#### Forward

| shape | ours | native embedding | Triton gather | ours/native |
|---|---:|---:|---:|---:|
| 1k×D128 | 0.0680ms | 0.0358ms | 0.2403ms | 0.526x |
| 16k×D128 | 0.0514ms | 0.0494ms | 2.2206ms | 0.963x |
| 131k×D128 | 0.1665ms | 0.1530ms | 16.9373ms | 0.919x |
| 16k×D512 | 0.0616ms | 0.0548ms | 8.7184ms | 0.889x |
| vocab128k 16k×D128 | 0.0514ms | 0.0515ms | 2.2458ms | 1.001x |

#### Backward

16k indices × D128：

| mode | ours | native |
|---|---:|---:|
| dense | 1.3306ms | 1.2993ms |
| inverse-frequency | 1.9562ms | XPU native 不支持 |

#### 仓库 perf gate

注册用例：

```text
ops.embedding.p800.forward
ops.embedding.native.forward
```

入库基线：

| case | latency | 带宽估算 |
|---|---:|---:|
| ops.embedding.p800.forward | 0.051ms | 167.9 GB/s |
| ops.embedding.native.forward | 0.052ms | 165.3 GB/s |

门禁结论：

```text
FAIL 0 · WARN 0 · NEW 0
```

#### A1 dispatch overhead（P800）

`aten::embedding` native、direct backend、A1 注册路径分别在独立子进程测量，
每次调用均读取一个输出元素强制完成。原始数据见
[dispatch_p800-kunlunxin.json](dispatch_p800-kunlunxin.json)。

| mode | median | p20 | p80 |
|---|---:|---:|---:|
| native `aten::embedding` | 0.0489ms | 0.0485ms | 0.0494ms |
| direct backend | 0.0749ms | 0.0743ms | 0.0759ms |
| A1 `F.embedding` | 0.0730ms | 0.0674ms | 0.0898ms |

> ⚠️ **A1 行作废待复测**（2026-09-24 发现）：当时 `bench_dispatch.py` 裸调
> `register_a1(...)`，返回的 `torch.library.Library` 无引用即被 GC 并
> **反注册**，该子进程实测的是未注册状态。因此原「A1 − native ≈ 0.0241ms、
> A1 与 direct 同档」的结论不可用；native / direct 两行不受影响，仍然有效。
> 本机无 `torch_xmlir`，P800 无法重测，需在 P800 环境复跑
> `script/bench_dispatch.py`。修复与 MLU 实测见
> [cambricon.md](cambricon.md) §7。

### 3. cambricon（MLU590）

数据：[perf_fp16_cambricon.json](perf_fp16_cambricon.json)、
[dispatch_cambricon.json](dispatch_cambricon.json)（warmup=20，iters=100，
每次读回一个输出元素强制完成；speedup = native/ours，**>1 表示 ours 更快**）。

#### Forward（fp16）

| shape | ours | native | Triton gather | ours/native |
|---|---:|---:|---:|---:|
| 1k×D128 | 0.0681ms | 0.0445ms | 0.2995ms | 0.654x |
| 16k×D128 | 0.0612ms | 0.0451ms | 2.3029ms | 0.736x |
| 131k×D128 | 0.0819ms | 0.0662ms | 失败（grid 65536>65535） | 0.809x |
| 16k×D512 | 0.0550ms | 0.0617ms | 10.5459ms | **1.123x** |
| vocab128k 16k×D128 | 0.0525ms | 0.0404ms | 2.3306ms | 0.769x |

#### Backward（16k×D128，fp16）

| mode | ours | native | ours/native |
|---|---:|---:|---:|
| dense | 0.2651ms | 0.2497ms | 0.942x |
| scale_grad_by_freq | 0.2944ms | 0.2796ms | 0.950x |

#### 仓库 perf gate

```text
ops.embedding.cambricon.forward   0.060ms · 142.8 GB/s
ops.embedding.native.forward      0.045ms · 187.9 GB/s
FAIL 0 · WARN 0 · NEW 0
```

`perf/baselines/cambricon.json` 共 33 条 case（新增本算子 2 条）。

#### A1 dispatch overhead（MLU，修复后）

| mode | median | p20 | p80 |
|---|---:|---:|---:|
| native `aten::embedding` | 0.0450ms | 0.0448ms | 0.0454ms |
| direct backend | 0.0600ms | 0.0596ms | 0.0608ms |
| A1 `F.embedding` | 0.1041ms | 0.1035ms | 0.1054ms |

A1 − native ≈ **+0.059ms**、A1 − direct ≈ **+0.044ms**；2026-09-25 复测 3 轮
A1 − native = 0.059 / 0.060 / 0.061ms，结论稳定。MLU 上 A1 比 native 慢
约 1.3 倍（0.045→0.104ms），主要来自 `F.embedding` 的 Python 归一化 +
`autograd.Function` 往返；P800 侧同口径数字待复测。

### 4. 分析

P800：

1. 生产路径与 native embedding 在 16k 以上基本持平；
2. 1k 小 shape 有 Python wrapper / 完成守卫开销；
3. Triton gather 正确但慢约 3.5-102x，不作为生产实现；
4. inverse-frequency fallback 填补 XPU native 缺口，而不是更快路径。

#### FLAG-OP/gatherFIX 对照

[FLAG-OP/gatherFIX](https://github.com/FLAG-OP/gatherFIX) 修复的是
Ascend `torch.gather` 非连续 index 的正确性。为确认它与 embedding
row lookup 的差异，`script/probe_gatherfix.py` 将其 stride-aware rank-5
算法特化到 P800 `weight[index]`：

| shape | native embedding | ours/index_select | gatherFIX 特化 |
|---|---:|---:|---:|
| 1k×D128 | 0.0386ms | 0.0392ms | 0.4213ms |
| 16k×D128 | 0.0705ms | 0.0738ms | 3.2452ms |
| 131k×D128 | 0.2696ms | 0.3595ms | 22.6192ms |
| 16k×D512 | 0.0636ms | 0.0763ms | 11.3235ms |
| vocab128k 16k×D128 | 0.0525ms | 0.0535ms | 3.3008ms |

精度为 0 error；性能为 native 的 **10.9-177.9x 延迟**。结论：gatherFIX
解决的是 Ascend correctness，不改变当前 P800 production 选择。

cambricon：

1. 两平台同为「原生 gather 委托」，ours/native 都落在 0.65-1.12x；
   差距主要是 ours 侧的 Python wrapper + 完成守卫，不是 kernel 慢；
2. 唯一稳定超过 native 的是 16k×D512（1.123x）——D 越大，
   `index_select` 的启动开销占比越小；
3. MLU 的 Triton gather 慢 6.7-171x，且 131k indices 直接撞
   `grid=65535` 上限失败，只能当精度对照；
4. `scale_grad_by_freq` 用原生分支代价 +11%（P800 手写补偿 +47%）；
5. A1 路径在 MLU 上比 native 慢 +0.059ms，是本算子在该栈上可量化的
   分发成本；P800 同口径待复测（dispatch 脚本 Library GC 缺陷）。

复现：

```bash
python3 script/bench_perf.py --device cuda:1 --dtype float16 \
  --json-out reports/perf_fp16_p800-kunlunxin.json
python3 scripts/perf_run.py --device p800-kunlunxin --pattern ops.embedding
python3 scripts/perf_compare.py --device p800-kunlunxin
python3 script/bench_dispatch.py --device cuda:1 \
  --json-out reports/dispatch_p800-kunlunxin.json

MLU_VISIBLE_DEVICES=7 python3 script/bench_perf.py --device mlu:0 --dtype float16 \
  --json-out reports/perf_fp16_cambricon.json
MLU_VISIBLE_DEVICES=7 python3 scripts/perf_run.py --device cambricon --pattern ops.embedding
MLU_VISIBLE_DEVICES=7 python3 scripts/perf_compare.py --device cambricon
MLU_VISIBLE_DEVICES=7 python3 script/bench_dispatch.py --device mlu:0 \
  --json-out reports/dispatch_cambricon.json
```

### 5. thead-ppu（PPU ZW810E）

数据：[perf_fp16_thead-ppu.json](perf_fp16_thead-ppu.json)、
[dispatch_thead-ppu.json](dispatch_thead-ppu.json)（warmup=5，iters=20，
每次读回一个输出元素强制完成；speedup = native/ours，**>1 表示 ours 更快**）。

#### Forward（fp16）

| shape | ours | native | ours/native |
|---|---:|---:|---:|
| 1k×D128 | 0.0286ms | 0.0239ms | 0.833x |
| 16k×D128 | 0.0359ms | 0.0307ms | 0.855x |
| 131k×D128 | 0.1033ms | 0.0982ms | 0.951x |
| 16k×D512 | 0.0359ms | 0.0307ms | 0.855x |
| vocab128k 16k×D128 | 0.0360ms | 0.0275ms | 0.764x |

#### Backward（16k×D128，fp16）

| mode | ours | native | ours/native |
|---|---:|---:|---:|
| dense | 0.1669ms | 0.1597ms | 0.957x |
| scale_grad_by_freq | 0.1842ms | 0.1771ms | 0.962x |

#### 仓库 perf gate

```text
ops.embedding.thead-ppu.forward   0.033ms · 254.97 GB/s
ops.embedding.native.forward      0.030ms · 286.90 GB/s
perf_compare: FAIL 0 · WARN 0（基线 thead-ppu.json 共 6 条, 含 T1 sdpa 4 条）
```

#### A1 dispatch overhead（独立子进程）

| mode | median | p20 | p80 |
|---|---:|---:|---:|
| native `aten::embedding` | 0.0281ms | 0.0278ms | 0.0283ms |
| direct backend | 0.0315ms | 0.0312ms | 0.0318ms |
| A1 `F.embedding` | 0.0441ms | 0.0432ms | 0.0448ms |

A1 − native ≈ **+0.016ms**、A1 − direct ≈ **+0.013ms**——比 MLU 的
+0.059ms 更低（PPU 栈 autograd 往返更便宜）。

thead-ppu 分析：

1. 三平台同为「原生 gather 委托」，ours/native 0.76-0.95x 与 p800
   （0.89-1.00x）/cambricon（0.65-1.12x）同带宽——差距是 ours 侧
   Python wrapper + 完成守卫，不是 kernel 慢；
2. gather 逐位（err=0）故无精度-性能权衡；
3. Triton gather 列缺证（dev 栈无 flag_gems，见 thead-ppu.md §6），
   两先例平台已有慢 11-171x 的结论，不影响生产选择；
4. `scale_grad_by_freq` 走原生分支代价 +10%（0.1669→0.1842ms），与
   MLU 的 +11% 同量级（P800 手写补偿 +47%）；
5. A1 路径 +0.016ms 是本算子在该栈上可量化的分发成本，三平台最低。

复现：

```bash
python3 script/bench_perf.py --device cuda:6 --dtype float16 \
  --json-out reports/perf_fp16_thead-ppu.json
python3 scripts/perf_run.py --device thead-ppu --pattern ops.embedding
python3 scripts/perf_compare.py --device thead-ppu
python3 script/bench_dispatch.py --device cuda:6 \
  --json-out reports/dispatch_thead-ppu.json
```

</details>
