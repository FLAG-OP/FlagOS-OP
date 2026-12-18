# spmm · 性能

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>index_add 组合自建（searchsorted 行展开 + fp32 累加分块; SPMM_ASCEND_CHUNK_ELEMS; 原生 Spar… | [thead-ppu](thead/thead-ppu/README.md)<br>index_add 组合自建（COO gather + fp32 累加） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失… | — | — | — |
| 性能 | [ascend910](ascend/ascend910/performance.md)<br>10 个计时步均值 75.165 ms 对照 693.101 ms；注入峰值 646.53 MB，对照为 CSR index_add，非厂商原生 | [thead-ppu](thead/thead-ppu/performance.md)<br>M=8192 K=64 N=64 nnz=5349：index_add 0.1195ms，暖进程native 0.014ms；原生另有冷启动和fp16缺口 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/performance.md)<br>2026-12-01报告记录replica步时134.3/137.9/137.6ms（基线/2块/不分块），峰值827.7/812.7/831.6MiB；… | — | — | — |
| 端到端 | [ascend910](ascend/ascend910/e2e.md)<br>kernel/op/framework 三层测试全绿 + 2 层 GCN consumer 基线/注入双跑（Ascend910_9382, 2026-12… | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1最小消费者。fp32两层GCN（4k节点）独立子进程双跑，baseline命中0/injected命中10；输出diff=2.2352e-8，2步传播… | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>最小消费者；✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次 | — | — | — |
| 证据等级 | [ascend910](ascend/ascend910/e2e.md)<br>C1 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910](ascend/ascend910/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>未声明 | — | — | — |
| 随包发布 | [ascend910](ascend/ascend910/README.md)<br>候选实测，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>候选实测环境 thead-ppu-c2，尚未批准 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 性能分册: spmm（2026-11-25/26, 真机 卡 6）

### 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

### 结果（原始 JSON 为准）

```
{"M": 8192, "K": 64, "N": 64, "nnz": 5349, "index_add_ms": 0.1195, "index_add_GFLOPS": 5.73, "native_ms": 0.014, "native_GFLOPS": 49.03, "reference_fp64_ms": 0.1261, "reference_fp64_GFLOPS": 5.43}
{"M": 16384, "K": 64, "N": 512, "nnz": 5122, "index_add_ms": 0.1189, "index_add_GFLOPS": 44.13, "native_ms": 0.0538, "native_GFLOPS": 97.43, "reference_fp64_ms": 0.2299, "reference_fp64_GFLOPS": 22.81}
{"M": 4096, "K": 128, "N": 64, "nnz": 10537, "index_add_ms": 0.1178, "index_add_GFLOPS": 11.45, "native_ms": 0.0141, "native_GFLOPS": 95.53, "reference_fp64_ms": 0.1264, "reference_fp64_GFLOPS": 10.67}
```

### 判读

原生 fp32 暖进程可用时更快, 但冷启动失败/fp16 缺口/C++ abort（probes/thead_dense_p0_report.md §三）使其不可作生产路径; index_add 组合为稳定基线。

### p800-kunlunxin-gems5（2026-11-30, 真机物理 XPU2, 暖态）

`script/bench_perf.py --profile p800-kunlunxin`（原始 JSON:
[perf_spmm_p800-kunlunxin.json](perf_spmm_p800-kunlunxin.json)）:

- native `torch.sparse.mm`: **全 dtype 失败**（cusparseCreate 初始化错误;
  与前置取证一致, 见 PLATFORM.md §2）
- index_add 组合: 8192×64×0.01×64 等 CASES 全部可用（如 M=16384,K=64,N=512,
  nnz 5135: 0.47 ms / 11.3 GFLOPS; M=4096,K=128,N=64: 0.53 ms）

三方对照（暖态, 前置探针 `sparse_upstream_triton` 项, 原始 JSON 在
probes/out/, PR for issue #65 分支）:

| shape | 上游 Triton（519ea4f3） | index_add 组合 | 稠密 mm |
|---|---|---|---|
| 4096², nnz 336321, N=64, fp32 | 32.5 ms（峰值 1 MiB） | 10.7 ms（168 MiB） | 6.8 ms（65 MiB） |
| 65536², nnz 2147575, N=64, fp32 | 编译期 OSError | 67.1 ms（1.08 GiB） | 1894 ms（16 GiB） |

#### P800 小规模训练步（2026-12-01 复测）

固定图、权重和种子，在三个独立进程中分别训练 20 步。图含 16384 个节点，特征宽度 64，密度 0.004。峰值显存从构图完成、释放临时张量并同步后开始统计。

| 运行方式 | 平均步时 | 峰值显存 | 原始记录 |
|---|---:|---:|---|
| 基线（显式 index_add） | 134.3 ms | 827.7 MiB | [基线 JSON](gowalla_p800_base.json) |
| A1 注入，分 2 块 | 137.9 ms | 812.7 MiB | [分块 JSON](gowalla_p800_inj_chunked.json) |
| A1 注入，不分块 | 137.6 ms | 831.6 MiB | [不分块 JSON](gowalla_p800_inj_full.json) |

三组 loss 轨迹逐值一致，两组注入各命中 40 次。两组注入相比，分块少用 18.9 MiB 峰值显存，平均每步多用 0.3 ms。[测试报告](test-report.md)


### Ascend 910（2026-12-08, issue #74）

- 短采样（warmup 20 + iters ≤100 + `torch.npu.synchronize`），
  **2026-12-08 修订轮（searchsorted 优化后）**:
  `(8192,64,64,d=0.01)` **0.460ms / 1.45 GFLOPS**;
  `(16384,64,512,d=0.005)` **0.516ms / 10.26 GFLOPS**;
  `(4096,128,64,d=0.02)` **0.267ms / 5.01 GFLOPS**。
  旧轮（优化前）1.13/4.76/2.05ms 保留于 git 历史；当前分册与
  `perf_spmm_ascend910.json` 一致（同一轮原始数据）。
- 原生对照: 三项均 `NotImplementedError (SparseCsrnpu addmm.out)`（归档）。
- 训练步（16384×64, 10 步，修订 SHA `86f67b4`）: baseline（历史
  index_add 回退, repeat_interleave）693.1ms / injected（searchsorted +
  index_add, need_dense 裁剪）75.2ms；分块峰值 646.5MB，不分块
  2756.0MB（步时 75.4ms）。原始数据:
  `gowalla_ascend_closure_20261208.json` / `..._full.json`（完整命令/
  分块环境/源码 SHA 已入 meta）。

</details>
