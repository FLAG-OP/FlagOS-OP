# spmm · 多平台合入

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

## 多平台合并流程（MERGE）— spmm

> 新平台实现合入本目录的固定流程。范式实证: thead-ppu（PR for #57, 首平台）
> → p800-kunlunxin（PR for #66）。核心原则: **黄金/测试/注册链复用, 只写
> kernel 本体**（`kernel/platform.py` 中性 facade 路由）。

### 七步流程（p800-kunlunxin 实际执行记录）

1. **黄金复用**: `goldendata/` 平台无关（CPU 生成, 24 例）, 新平台直接跑
   `script/check_accuracy.py --profile p800-kunlunxin`——不过黄金不谈合并
   （实测 24/24 PASS, worst 3.9e-3）
2. **kernel 本体**: `kernel/p800_kunlunxin.py`——`spmm` / `spmm_backward` /
   `PLATFORM` / `_DEVICE_PROBE` 四件套（index_add 组合 + fp32 累加分块,
   `SPMM_P800_CHUNK_ELEMS` 环境变量; 取证见 probes/p800_dense_sparse_report.md）
3. **facade**: `kernel/platform.py`——`PLATFORM_MODULES` 映射 + 中性
   `spmm` / `spmm_backward`（thead_ppu 加中性别名, 行为不变）
4. **register 选择器**: `register.py` 的 `_BACKENDS` 加一行 + AutogradCUDA/CUDA
   双候选按**栈身份**路由（torch_xmlir 可导入 → p800; 设备名含 PPU → thead;
   进程级缓存, embedding 同款）——CSR 张量的拦截键两平台同为 `AutogradCUDA`
5. **_profile 探测链**: `_profile.py` 加 p800 分支（默认 `cuda:1`, 环境变量
   `SPMM_TEST_DEVICE` 可覆盖; 自动探测链 mlu → xmlir → PPU → npu → cpu 与
   sdpa/embedding 对齐）
6. **三层验证**: `python3 example.py p800-kunlunxin` 一键（kernel / op /
   framework 全绿）; `script/gowalla_replica.py` baseline/injected 双跑;
   `python3 ops/test_packaging.py` 全算子包化扫描
7. **文档同步**: README / REPORT 平台列、reports/ 增量、本文件与
   PLATFORM.md §2、catalog.yaml、env lock、CHANGELOG

### 验证矩阵终态（两平台）

| 层 | 命令 | 结果 |
|---|---|---|
| kernel（thead-ppu） | `python3 test/kernel_level.py thead-ppu` | PR for #57 已交付（ppu 侧记录） |
| kernel（p800-kunlunxin） | `python3 test/kernel_level.py p800-kunlunxin` | ✅ max_err 1.95e-3（bf16 档内）; 分块 vs 不分块 diff=0 |
| op（p800-kunlunxin） | `python3 test/op_level.py p800-kunlunxin` | ✅ 拦截 5 次; 稠密 mm 不受扰; 反向 dB 对拍; inference_mode 边界如实记录 |
| framework（p800-kunlunxin） | `python3 test/framework_level.py p800-kunlunxin` | ✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次命中 |
| Gowalla replica（p800-kunlunxin） | `script/gowalla_compare.py` 对照三份归档 | 20 步 loss 逐值一致，分块和不分块注入各命中 40 次。[步时、显存与原始数据](reports/performance.md) |
| 黄金（CPU 生成, 双平台共用） | `script/check_accuracy.py` | ✅ 24/24, worst 3.9e-3 |
| 包化共存 | `python3 ops/test_packaging.py` | P800 容器缺少 `torch_npu`，完整检查在导入阶段退出。[测试报告](reports/test-report.md) |

### 合并冲突解决范式

- 文档冲突: 双方内容**并列**（PLATFORM.md 按平台分节）, 不删任何一方
- 代码冲突: 统一采 **platform facade** 新范式（`kernel/platform.py` 中性
  API; 旧 `_load_backend` / 裸 `from kernel.thead_ppu import` 全部迁移）
- rebase 后必须: 本机全链回归 + `ops/test_packaging.py`（多算子同进程）
  双绿才可合并


### Ascend 910 合入记录（issue #74, 2026-12-08）

- `kernel/ascend910.py`: index_add 组合（searchsorted 行展开 + fp32 累加
  分块 `SPMM_ASCEND_CHUNK_ELEMS`）; 双键注册。
- 原生 `SparseCsrnpu` 缺口真机复现; 三层/黄金/性能全绿;
  Gowalla 形态训练步闭环 PASS（reports/ascend910.md）。
- 缺件: ops-sparse arch22 原件、910C 历史 Gowalla 报告、
  FlagScale+Torch-FL 训练入口（issue #74 第 2 条要求登记）。

</details>
