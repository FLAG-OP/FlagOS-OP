# spmm · 算子使用与交付

<!-- operator-reports:begin -->
## 公共契约与使用入口

CSR SpMM，aten::_sparse_mm 与 torch.sparse.mm 入口，对应 issue #57/#66。

数学与输入语义见 [独立参考实现](reference.py)，调用示例见 [example.py](example.py)，注入接口见 [register.py](register.py)。

输入 dtype、shape、布局、前反向及回退支持按下表各 profile 分别说明。开发验证可在仓库根目录运行 `python3 ops/spmm/example.py <profile>`，发布包的安装与启用方式见 [安装说明](../../docs/installation.md)。

## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](reports/ascend/ascend910/README.md)<br>index_add 组合自建（searchsorted 行展开 + fp32 累加分块; SPMM_ASCEND_CHUNK_ELEMS; 原生 Spar… | [thead-ppu](reports/thead/thead-ppu/README.md)<br>index_add 组合自建（COO gather + fp32 累加） | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失… | — | — | — |
| dtype | [ascend910](reports/ascend/ascend910/development.md)<br>历史测试表列出 fp32, fp16；具体方向、布局和容差见定位章节，不外推所有输入 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>实测覆盖fp32 / fp16 / bf16；本记录仅为thead-ppu开发栈 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>历史测试表列出 fp32, fp16；具体方向、布局和容差见定位章节，不外推所有输入 | — | — | — |
| shape / 布局 | [ascend910](reports/ascend/ascend910/development.md)<br>训练步 CSR 16384×16384，nnz=5368709，feature=64，seed=20261201 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>测试覆盖5000/5120/4097/1023/3072尾块尺寸及单行、空等边界用例；支持或报错语义按测试记录 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>台账N64/512、非整倍数K、小N和空行/重复列/无序索引；训练replica16384节点×64维，nnz1074350，2块 | — | — | — |
| 注册与分发 | [ascend910](reports/ascend/ascend910/development.md)<br>AutogradPrivateUse1 和 PrivateUse1 双键。inference_mode 下 CSR 走 SparseCsrPrivateU… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>AutogradCUDA；op层命中5次，inference_mode命中0，本C1记录不借用C2基键路径 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>aten::_sparse_mm@AutogradCUDA 拦截5次；稠密mm不受扰；inference_mode零命中并抛原生cusparseCreate错误 | — | — | — |
| 前向 / 反向 | [ascend910](reports/ascend/ascend910/development.md)<br>同起点单次更新对照 update_ok=true，包含 dW 与梯度 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>GCN的w1/w2梯度diff=1.0914e-11/2.1828e-11且finite；fp16溢出反例升fp32归约后d_vals=0，无NaN | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>kernel覆盖d_vals/dB，Op层dB对拍；4k节点2层GCN两级梯度差&#91;0,0&#93; | — | — | — |
| Kernel | [ascend910](reports/ascend/ascend910/test-report.md)<br>✅ max_err 1.95e-3; 分块 diff 2.38e-7; 8192×64×64 0.48ms / 1.42 GFLOPS | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>三 dtype、精度及哨兵通过，max_err=0.0008873115；原报告该样本nnz=5330 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>✅ {'ok': True, 'max_err': 0.001953125, 'sentinel': 'deterministic+sensitive',… | — | — | — |
| Op | [ascend910](reports/ascend/ascend910/test-report.md)<br>反向 dB 对照及计数检查通过，拦截 5 次，稠密 mm 未受影响，保留原生推理异常 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>注册/精度/反向与回退验证通过；op层拦截5次，dense_mm_untouched=True | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>✅ 拦截 5 次; 稠密 mm 不受扰; inference_mode 边界如实记录（穿透调用抛 cusparseCreate 错） | — | — | — |
| Framework | [ascend910](reports/ascend/ascend910/test-report.md)<br>4096 节点 fp32 两层 GCN，注入 10 次，输出和传播差为 0，梯度差不超过 7.3e-12 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>fp32两层GCN（4k节点）独立子进程双跑，baseline命中0/injected命中10；输出diff=2.2352e-8，2步传播diff=5.8… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次 | — | — | — |
| 黄金 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>✅ 24/24 PASS, worst 3.906e-3 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>24/24 PASS，报告 worst=9.533e-4 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>✅ spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03 | — | — | — |
| 精度 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>loss abs=0，dW rel=0.0137680，grad rel=8.37049e-7；GEMM 档容差 rel=0.05 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>24/24 PASS，报告 worst=9.533e-4；黄金实测记录，容差规则见精度分册，未将阈值作为误差 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03 | — | — | — |
| 性能 | [ascend910](reports/ascend/ascend910/performance.md)<br>10 个计时步均值 75.165 ms 对照 693.101 ms；注入峰值 646.53 MB，对照为 CSR index_add，非厂商原生 | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>M=8192 K=64 N=64 nnz=5349：index_add 0.1195ms，暖进程native 0.014ms；原生另有冷启动和fp16缺口 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/performance.md)<br>2026-12-01报告记录replica步时134.3/137.9/137.6ms（基线/2块/不分块），峰值827.7/812.7/831.6MiB；… | — | — | — |
| 端到端 | [ascend910](reports/ascend/ascend910/e2e.md)<br>kernel/op/framework 三层测试全绿 + 2 层 GCN consumer 基线/注入双跑（Ascend910_9382, 2026-12… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1最小消费者。fp32两层GCN（4k节点）独立子进程双跑，baseline命中0/injected命中10；输出diff=2.2352e-8，2步传播… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>最小消费者；✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次 | — | — | — |
| 证据等级 | [ascend910](reports/ascend/ascend910/e2e.md)<br>C1 | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910](reports/ascend/ascend910/README.md)<br>PASS | [thead-ppu](reports/thead/thead-ppu/README.md)<br>未声明 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>未声明 | — | — | — |
| 随包发布 | [ascend910](reports/ascend/ascend910/README.md)<br>候选实测，尚未批准 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>候选实测环境 thead-ppu-c2，尚未批准 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## spmm-op: `aten::_sparse_mm` 多平台实现（thead-ppu / p800-kunlunxin）

> 按 FlagOS-OP 算子模板交付（issue #57 / #66）。CSR × dense（torch.sparse.mm 入口;
> Gowalla 训练链路消费位）。
> 平台: thead-ppu（PPU-ZW810E ×16）与 p800-kunlunxin（P800 OAM, XMLIR 伪装 CUDA;
> 5.0 栈 profile `p800-kunlunxin-gems5`）。
> C2 真实引擎证据分别归 thead-ppu-c2 / p800-kunlunxin-gems5 栈 profile 承接
> （Gowalla 训练入口待台账方提供, 现有 Gowalla replica 为 C1 口径）。

### 一页看全

| 项 | 值 |
|---|---|
| 算子 | `aten::_sparse_mm` |
| 平台 | thead-ppu（PPU-ZW810E; torch 2.10.0 / triton 3.6.0）· p800-kunlunxin（P800 OAM; torch 2.9.0+cu129 / torch_xmlir 1.0.0.1 / FlagGems 5.0.0） |
| 路线 | A1 · index_add 组合自建 |
| 生产实现 | index_add 组合自建（COO gather + fp32 累加; COO 组合反向）; p800 加累加分块（`SPMM_P800_CHUNK_ELEMS`） |
| 关键结论 | 两平台原生均不可用（thead: cusparse 缺口+abort; p800: cusparseCreate 全 dtype 失败）→ 自建；黄金 worst p800 3.9e-3 rel；GCN 消费 10 次（p800）+ Gowalla replica 双跑 loss 轨迹一致 |
| 验证 | p800 三层全绿 + 黄金 24/24 PASS worst=3.906e-03 + framework 消费取证（2026-11-30, 物理 XPU2; thead-ppu 侧 2026-11-25/26） |

### 快速开始

```bash
cd ops/spmm
python3 example.py thead-ppu                       # 三层一键
python3 script/gen_golden.py --device cpu          # 黄金生成
python3 script/check_accuracy.py --impl native --device cuda:6
python3 script/bench_perf.py --device cuda:6 --json-out reports/perf.json
```

平台绑定（两平台的注册键/原生缺口/分块/Gowalla 状态）见 [PLATFORM.md](PLATFORM.md)；
多平台合并流程见 [MERGE.md](MERGE.md)；完整验证矩阵与证据见 [REPORT.md](REPORT.md)。

### p800-kunlunxin 快速开始

```bash
cd ops/spmm
python3 example.py p800-kunlunxin                   # 三层一键（cuda:1 = 物理 XPU2）
python3 script/check_accuracy.py --profile p800-kunlunxin --device cuda:1
python3 script/bench_perf.py --profile p800-kunlunxin --json-out reports/perf_spmm_p800-kunlunxin.json
```

以下命令复现 P800 验收使用的三组训练步。每次运行的结果写入临时目录。

```bash
run_dir=$(mktemp -d)
python3 script/gowalla_replica.py --profile p800-kunlunxin --density 0.004 --mode baseline --json-out "$run_dir/base.json"
python3 script/gowalla_replica.py --profile p800-kunlunxin --density 0.004 --mode injected --chunk-elems 67108864 --json-out "$run_dir/chunked.json"
python3 script/gowalla_replica.py --profile p800-kunlunxin --density 0.004 --mode injected --chunk-elems 0 --json-out "$run_dir/full.json"
python3 script/gowalla_compare.py --base "$run_dir/base.json" --inj-chunked "$run_dir/chunked.json" --inj-full "$run_dir/full.json"
```

</details>
