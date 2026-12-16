# spmm · 开发

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>index_add 组合自建（searchsorted 行展开 + fp32 累加分块; SPMM_ASCEND_CHUNK_ELEMS; 原生 Spar… | [thead-ppu](thead/thead-ppu/README.md)<br>index_add 组合自建（COO gather + fp32 累加） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失… | — | — | — |
| dtype | [ascend910](ascend/ascend910/development.md)<br>历史测试表列出 fp32, fp16；具体方向、布局和容差见定位章节，不外推所有输入 | [thead-ppu](thead/thead-ppu/development.md)<br>实测覆盖fp32 / fp16 / bf16；本记录仅为thead-ppu开发栈 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/development.md)<br>历史测试表列出 fp32, fp16；具体方向、布局和容差见定位章节，不外推所有输入 | — | — | — |
| shape / 布局 | [ascend910](ascend/ascend910/development.md)<br>训练步 CSR 16384×16384，nnz=5368709，feature=64，seed=20261201 | [thead-ppu](thead/thead-ppu/development.md)<br>测试覆盖5000/5120/4097/1023/3072尾块尺寸及单行、空等边界用例；支持或报错语义按测试记录 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/development.md)<br>台账N64/512、非整倍数K、小N和空行/重复列/无序索引；训练replica16384节点×64维，nnz1074350，2块 | — | — | — |
| 注册与分发 | [ascend910](ascend/ascend910/development.md)<br>AutogradPrivateUse1 和 PrivateUse1 双键。inference_mode 下 CSR 走 SparseCsrPrivateU… | [thead-ppu](thead/thead-ppu/development.md)<br>AutogradCUDA；op层命中5次，inference_mode命中0，本C1记录不借用C2基键路径 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/development.md)<br>aten::_sparse_mm@AutogradCUDA 拦截5次；稠密mm不受扰；inference_mode零命中并抛原生cusparseCreate错误 | — | — | — |
| 前向 / 反向 | [ascend910](ascend/ascend910/development.md)<br>同起点单次更新对照 update_ok=true，包含 dW 与梯度 | [thead-ppu](thead/thead-ppu/development.md)<br>GCN的w1/w2梯度diff=1.0914e-11/2.1828e-11且finite；fp16溢出反例升fp32归约后d_vals=0，无NaN | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/development.md)<br>kernel覆盖d_vals/dB，Op层dB对拍；4k节点2层GCN两级梯度差&#91;0,0&#93; | — | — | — |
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

## 开发报告: spmm（issue #57, 2026-11-25/26）

### 1. 语义定义
CSR × dense（torch.sparse.mm 入口; Gowalla 训练链路消费位）。参考实现 `reference.py`（fp32 内部精度 + cast 回,
docs/acceptance.md 参考实现约定）; 判卷口径见 accuracy.md。

### 2. 实现选型
index_add 组合自建（COO gather + fp32 累加; COO 组合反向）。选型依据（真机探针 probes/thead_dense_p0_probe.py, 卡6）:
- 原生可用性与精度取证 → 复用/自研裁定;
- redispatch 键口径: **后端键 CUDA** 与直调逐位一致;
  CompositeExplicitAutograd 落 ATen 组合分解, 半精度分化（bf16 LN 差 0.031 实证）;
- 注册键口径: **AutogradCUDA**（CUDA 基键注册会覆盖该栈 autocast 粘合并
  致同键 redispatch 重入——RecursionError 实证）。

### 3. dispatch 证据链
注册 `aten::_sparse_mm@AutogradCUDA`; op 层拦截/回退/反向三段验证全绿
（intercepted_calls 见 test-report.md）。

### 4. 测试设计
三层覆盖要点: 非 BLOCK 整倍数维度（3072/5000/5120/4097/1023, #15a 教训）、
三 dtype、哨兵（确定性 + 输入敏感）、边界输入、反向对拍（vs fp32/CPU 参考）。

### 5. 黄金与精度
CPU 权威黄金（seed 可复现 + sha256 索引）; 官方 CPU ATen 语义对拍内建于
gen_golden; 真机校验结果见 accuracy.md。

### 6. 性能
短采样 + synchronize 口径; native/direct/reference 三方对照,
数字见 performance.md（可由 script/bench_perf.py 复现）。

### 7. 交付物
README / REPORT / PLATFORM / reports 四件套 / goldendata（spec+README,
data 不入库）/ script 三件套 / test 三层 / example 一键 / probes 取证。

### p800-kunlunxin 第二平台（issue #66, 2026-11-30）

- 前置取证（probes/p800_dense_sparse_probe.py, PR for issue #65 分支）:
  原生 CSR SpMM 全 dtype `cusparseCreate` 失败; 上游 FlagGems Triton
  kernel（519ea4f3, 安装版没有）慢 ~3× 且有编译失败/进程硬退出 → 按 issue
  「原生不可用 → 自建」分支处理, 实现与 thead-ppu 同构（index_add 组合）。
- 平台差异与改进: fp32 累加临时张量（`nnz×N`）在 Gowalla 规模下达 GB 量级 →
  p800 后端按元素数分块（默认每块 ≤ 64M fp32 元素 ≈ 256 MiB,
  `SPMM_P800_CHUNK_ELEMS` 可调; 0 = 不分块即 thead-ppu 行为）; 实测分块与
  不分块 diff=0。
- 平台事实修正: `torch.spmm is torch.mm` 在 p800 wheel 上为 False
  （thead-ppu 上为别名）——两平台均不注册 `torch.spmm`, 稠密行为保留。
- CSR 张量 dispatch key: p800 上为 `SparseCsrCUDA, …, AutogradCUDA`,
  AutogradCUDA 注册实测可拦截; SparseCsrCUDA 键注册被该组合遮蔽（实验记录）。
- Gowalla 真实训练入口: 公开 FlagScale 源检索不到 Gowalla/LightGCN 代码,
  容器无 FlagScale/数据——待台账方提供入口后补 C2; 本轮以同构训练步
  replica + 2 层 GCN consumer 交付 C1。

</details>
