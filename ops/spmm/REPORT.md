# spmm · 交付总结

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

## 算子总体报告: spmm（aten::_sparse_mm）

> 交付批次: issue #57（平头哥真武 810E, 2026-11-25/26）· issue #66（昆仑芯 P800, 2026-11-30）
> 设备: PPU-ZW810E（卡 6）· Kunlunxin P800 OAM（物理 XPU2, xpu-smi 空闲确认）
> 环境: thead-ppu 侧 flagos-ppu-wt-dev 基座; p800 侧 `flagos-p800-gems5-vllm0202-dev`
> （torch 2.9.0+cu129 / torch_xmlir 1.0.0.1 / FlagGems 5.0.0, check_env 9/9）
> 本页是验证矩阵汇总; 使用入口见 README, 平台绑定见 PLATFORM, 实验数据在 reports/。

### 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · index_add 组合自建 | kernel/thead_ppu.py + kernel/torch_level.py | index_add 组合自建（COO gather + fp32 累加; COO 组合反向） | ✅ |
| p800-kunlunxin | A1 · index_add 组合自建 + fp32 累加分块 | kernel/p800_kunlunxin.py + kernel/platform.py | index_add 组合自建（fp32 累加分块, `SPMM_P800_CHUNK_ELEMS`; COO 组合反向） | ✅ |

### 验证矩阵

#### thead-ppu（2026-11-25/26, 真机 卡 6）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py thead-ppu` | ✅ |
| op 层 | `test/op_level.py thead-ppu` | ✅ |
| 应用层 | `test/framework_level.py thead-ppu` | ✅ |
| 黄金 | `script/check_accuracy.py` | native: spmm: native @ cuda:6 24 / 24 PASS, worst=9.533e-04 |
| 性能 | `script/bench_perf.py` | 见 [reports/performance.md](reports/performance.md) |

#### p800-kunlunxin-gems5（2026-11-30, 真机物理 XPU2）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py p800-kunlunxin` | ✅ max_err 1.95e-3（bf16 档内）; 分块 vs 不分块 diff=0 |
| op 层 | `test/op_level.py p800-kunlunxin` | ✅ 拦截 5 次; 稠密 mm 不受扰; inference_mode 边界如实记录（穿透调用抛 cusparseCreate 错） |
| 应用层 | `test/framework_level.py p800-kunlunxin` | ✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次 |
| Gowalla replica | `script/gowalla_replica.py --mode baseline / injected` | ✅ loss 轨迹逐值一致; 复审后步时 134.3 / 137.9 / 137.6 ms（baseline / 分块 / 不分块）; 峰值 827.7 / 812.7 / 831.6 MiB；详细数据见 `reports/test-report.md` |
| 黄金 | `script/check_accuracy.py --profile p800-kunlunxin` | spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03 |
| 性能 | `script/bench_perf.py --profile p800-kunlunxin` | native 全 dtype 失败（cusparseCreate）; index_add 见 [reports/performance.md](reports/performance.md) |

### 证据等级

- 当前: **C1**（framework 层 mini consumer 基线/注入双跑, 恒等/梯度对拍;
  mini consumer 只能支撑 C1——docs/testing.md 证据等级表）。
- **C2 补充验证（2026-11-28, thead-ppu-c2 锁定栈 torch 2.11.0）**: 三层
  全绿复跑（kernel/op/framework 3/3 PASS; baseline_calls=0 /
  injected_calls=10; out_diff 2.2e-8, grad_diff ~1e-11, 2 层 GCN
  consumer）——交付路径在目标镜像大版本（2.10→2.11）下行为一致。
  C2 栈上原生 CSR SpMM 缺口同步复现（隔离探针 C++ abort rc=-6, 原始
  JSON 见 PR #61 分支 probes/out/thead_dense_p0_probe_full_c2stack_
  2026-11-28.json）。
- **C2（Gowalla 真实训练双跑）**: 待训练环境。执行清单见
  [gowalla-c2-runbook.md](reports/gowalla-c2-runbook.md)（调用点映射/
  环境/双跑步骤/判卷口径/采集清单; Torch-FL + FlagScale 训练栈不在
  当前容器——2026-11-28 核实 `torch_fl`/`flagscale` 均缺席）;
  按验收标准 C2 合并门禁清单执行, 完成前不写「C2 成立」。

### 遗留与边界

- inference_mode 下注册零命中（known-issues #19.3, Autograd* 键通病）——
  如实登记为平台边界, 不影响 grad/no_grad 口径拦截。
- 平台分化与绑定结论逐条见 [PLATFORM.md](PLATFORM.md)。


### Ascend 910 平台记录（issue #74, 2026-12-08）

- 实现: index_add 组合自建（`kernel/ascend910.py`; searchsorted 行展开 +
  fp32 累加分块），原生 CSR/COO SpMM 真机不可用。
- 三层验证: kernel/op/framework ✅；黄金 24/24 PASS（worst 3.906e-3）；
  2 层 GCN consumer out/grad diff 0.0，注入 10 次。
- 训练步闭环（Gowalla 形态 16384×64, 10 步，修订 SHA `86f67b4`）:
  loss_rel=0，dW_rel 1.38e-2，grad_rel 8.4e-7，update PASS；步时
  75.2ms vs 历史 index_add 回退 693.1ms；分块峰值 646.5MB（不分块
  2756.0MB），phase_assert 全真。
- 缺件: ops-sparse arch22 原实现/缓存插件仓库与 commit、910C Gowalla
  历史报告、FlagScale+Torch-FL 训练入口——详见 `reports/ascend910.md §5`。
- 证据等级: catalog ascend 记录 C1（complete-pending-review）。

</details>
