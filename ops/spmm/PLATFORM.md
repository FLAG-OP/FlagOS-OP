# spmm · 平台绑定

<!-- operator-reports:begin -->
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

## 平台绑定清单（Platform Binding）— spmm

> 两平台交付: **thead-ppu**（issue #57, 首平台）与 **p800-kunlunxin**
> （issue #66, 本轮新增）。各节记录不可凭直觉搬运的绑定结论; 跨平台移植时
> 逐项重验, 不要把单平台实验结果当成普适行为。可复用（平台无关）:
> `reference.py`（fp64 独立参考）、`goldendata/`（CPU 生成）、`test/` 三层与
> `script/`（`SPMM_PROFILE` / `--profile` 切平台）、A1 注册骨架
> （`register.py`, 自带反向）。

### 1. thead-ppu（issue #57, 首平台）

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, COO 组合反向） |
| 原生缺口 | `cusparseSpMM_bufferSize not implemented`（fp16 稳定/fp32 冷启动不稳定）+ 组合探针 **C++ abort**（returncode -6）——原生不可作生产, 证据见 probes/thead_dense_p0_report.md §三; **C2 锁定栈（torch 2.11.0）同缺口复现**（隔离探针 abort rc=-6, 原始 JSON 见 PR #61 分支 probes/out/thead_dense_p0_probe_full_c2stack_2026-11-28.json; 与 Torch-FL `addmm.out` compressed → cuSPARSE SpMM 委托路径同源, csrc/aten/sparse_csr_ops.cc @892432b） |
| 注册 key | `AutogradCUDA`（thead 范式, COO 组合反向; 该栈 CSR 张量经 AutogradCUDA 拦截可用） |
| 原生缺口 | `cusparseSpMM_bufferSize not implemented`（fp16 稳定/fp32 冷启动不稳定）+ 组合探针 **C++ abort**（returncode -6）——原生不可作生产, 证据见 probes/thead_dense_p0_report.md §三 |


---

### 3. ascend910（issue #74, 2026-12-08）

| 绑定项 | 结论 |
|---|---|
| 注册 key | **双键 `AutogradPrivateUse1` + `PrivateUse1`**（grad/no_grad 走 Autograd 键; inference_mode 的 CSR dispatch 走 `SparseCsrPrivateUse1`，基键未覆盖——训练口径不受影响，如实登记） |
| 原生缺口 | `torch.sparse.mm(CSR)` → `aten::addmm.out` 无 `SparseCsrnpu` kernel; COO → `aten::addmm` NPU 不支持（真机原始错误见 reports/ascend910.md §1） |
| 实现 | index_add 组合 + fp32 累加; rows 用 `searchsorted(crow, arange(nnz), right=True)-1`（与 repeat_interleave 逐位等价, 5.36M nnz 654ms→28ms）; 分块 `SPMM_ASCEND_CHUNK_ELEMS`（默认 64M fp32） |
| 反向 | d_vals/dB 组合; `need_vals/need_dense` 按 autograd 需求跳过半边 |
| 边界 | 非 CSR 输入按 **`CompositeImplicitAutograd`** 原生组合回退（绕开本文件注册，防同键递归；原生结果/错误保持、计数不增）; 混 dtype 显式报错; inference_mode 穿透报原生缺失（训练不依赖） |
| 证据 | `reports/ascend910.md` · `reports/perf_spmm_ascend910.json` · `reports/gowalla_ascend_closure_20261208*.json` |

</details>
