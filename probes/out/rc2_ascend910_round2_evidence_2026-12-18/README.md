# RC2 #86 第二轮材料：上游问题最小复现、FlagFix 检索与 Triton 探测证据

关联 issue #86。本目录与 #90（RC2 原始证据）、#91 的诊断包分别存放。第 1 到 3 节只用 FlagGems 5.3.5 或工具自身，不经过候选包；第 5 节的修复后小训练步按复审要求使用官方候选 wheel。只记录，不判定。

2026-12-22 按管理方复审补了三部分：`square-fix/`（分组对照、补丁、修复后小训练步）、第 5 节的短序列 dQ NaN 跟踪、第 6 节的路径脱敏说明。

## 1. 全量 `flag_gems.enable()` 下 `Tensor.square()` 的反向断链

交接包 spmm 消费者的 loss 是 `out.square().mean()`，all 模式是全量 `flag_gems.enable()`，所以 `spmm` 的 all 模式两个梯度为零。

- 脚本：`probes/ascend910_flaggems_square_autograd_probe.py`。输入固定，分“原生”和 `flag_gems.enable()` 两个状态各跑一遍。
- 输出：`probes/out/ascend910_flaggems_square_autograd_probe_2026-12-18.json`。

| 求梯度的表达式 | 原生 | `flag_gems.enable()` |
|---|---|---|
| `x.square().mean()` | 梯度正常 | **未在图中使用**（断链） |
| `x.pow(2).mean()` | 梯度正常 | 梯度正常 |
| `(x * x).mean()` | 梯度正常 | 梯度正常 |
| `x.pow(2).sum()` | 梯度正常 | 梯度正常 |
| `x.mean()`、`x.sum()` | 梯度正常 | 梯度正常 |

失败信息是 `One of the differentiated Tensors appears to not have been used in the graph`。

消费者的 out、loss、dvalues、dRHS（与候选 SpMM 相同的 `index_add` 组合上套用 square loss）：

| 状态 | out | loss | dvalues | dRHS |
|---|---|---|---|---|
| 原生 | 与 CPU fp64 一致 | 0.016571667045 | `[0.013690, -0.021696668, 0.026386667, 0.026683334]` | 正常，与 CPU fp64 一致 |
| `flag_gems.enable()` | 有限 | 求梯度时报错 | 报错 | 报错 |

本栈原生 CSR matmul 不可用（`NotImplementedError: Could not run 'aten::addmm.out' with arguments from the 'SparseCsrnpu' backend`），所以纯 FlagGems 复现用 `index_add` 组合替代 CSR。候选包在交接包消费者上的对应记录摘在 `spmm-consumer-from-diagnostic-report.json`（来自 #91 诊断 wheel 的 48/49 报告）：

| 模式 | `_sparse_mm` | out | loss | dvalues | dRHS |
|---|---|---|---|---|---|
| only | 命中 6，失败 0 | 正常 | 0.000937329838 | `[0.001434591, -0.001240912, 0.00157145, 0.001173775]` | 正常 |
| all | 命中 6，失败 0 | 与 only 一致 | 0.000937329780 | 全 0 | 全 0 |
| context | 命中 6，失败 0 | 正常 | 0.000937329838 | 与 only 一致 | 正常 |
| spawn | 命中 6，失败 0 | 正常 | 0.000937329838 | 与 only 一致 | 正常 |

改 loss 或选择性启用只用于定位；正式验收保留原始 CSR、square loss 和默认全量启用。

**2026-12-22 补充，见 [`square-fix/README.md`](square-fix/README.md)。**

- 昇腾栈上的注册键：全量启用后 `aten::square` 的 `PrivateUse1` 是 FlagGems 的 kernel，`AutogradPrivateUse1` 是 torch_npu 为所有算子统一登记的后端回退（`VariableFallbackKernel.cpp:233`），`grad_fn` 变成 `CppFunction`。上游 v5.3.5 标签源码复现同样结果。
- 七组对照里，只把非原地 `square` 移出注册集、给隔离副本打补丁、上游标签打补丁这三种做法都让梯度恢复，对 `2x/N` 的误差 1.5e-8。打补丁的两个组保留 Triton 的 `x * x`，前向误差为 0；移出注册集会走 `pow(x, 2)`，前向误差 4.77e-7。
- 官方 wheel 下原始 CSR + `square().mean()` 小训练步：修复前 dvalues、dRHS 全零（0/4、0/12），修复后 4/4、12/12 非零，误差 9.67e-11、3.45e-10。
- `square_` 与 `square.out` 另有两处独立偏差，单列未修：全量启用下 `square_` 作用于非叶子时梯度静默出错（误差 0.92），作用于需要梯度的叶子时不报错并改写叶子；`square.out` 对需要梯度的输入由报错变成静默返回。
- 上游 FlagGems#12606 已列出 `square` 与 `square_`，修复方向见 FlagGems PR #12604。本补丁与它一致。

## 2. FlagFix 检索（固定 `59b50322f45fe917d1afe96c3b808078cfa26c03`）

在独立工具环境里安装，没有改动共享 site-packages：

```bash
git fetch --depth 1 origin 59b50322f45fe917d1afe96c3b808078cfa26c03 && git checkout --detach FETCH_HEAD
git submodule update --init --recursive
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -e .
FF=.venv/bin/flag-fixes
"$FF" --root . list                                   # 退出 0
"$FF" --root . show pow-square-ascend                 # 退出 0
"$FF" --root . show gelu-5867                         # 退出 0
"$FF" --root . show sdpa-efficient-attention-nan      # 退出 0
```

输出在 `flagfix/`：`list.txt`、三份 `show_*.txt`，以及对照本机文件后的 `applicability.json`。

目录共 23 个条目，只有 `reranker-last-token-logits` 是 `deployable: true`。没有针对 `aten::square` 反向断链、昇腾短序列 dQ NaN、embedding 结果键或 `check_env` 导入顺序的条目。

| 条目 | 目标 | 与本机 FlagGems 5.3.5 的关系 | 结论 |
|---|---|---|---|
| `gelu-5867` | `ops/gelu.py`、`fused/geglu.py`、`fused/gelu_and_mul.py`；ascend；未声明基线 | 三个文件的 SHA256 都等于条目的 after 快照 | 路径命中（本仓 gelu 的 Ascend 实现直接调 FlagGems 的 `ops/gelu.py`），但修复内容已包含，无需安装 |
| `pow-square-ascend` | `_ascend/ops/pow.py`；基线 `v5.3.5-3-gc107b31` | 哈希与 before、after 都不符 | 不适用。#93 的 gelu 用例不经过这个算子级包装层，故障签名（fp32 平方前向精度）也不吻合 |
| `sdpa-efficient-attention-nan` | `ops/attention.py` 前向；thead；基线 5.4.0 | 哈希不符 | 不适用。出问题的是 `flash_attention_backward.py` 的 `_flash_attn_bwd_dq_fused` |

`check`、`plan`、`apply`、`verify`、`rollback` 都没有执行：没有故障签名与基线同时吻合的条目，相关条目在该提交都是 `deployable: false`。

**阻塞项。** 本机 FlagGems 是镜像构建时从 `file:///<image-build-dir>/FlagGems` 安装的，该目录在本机不存在，所以没有“与设备实际加载版本一致、含 `src/flag_gems/` 的独立源码副本”可用。已回传版本（5.3.5）和这个阻塞，没有去改共享 site-packages。

为确认公开源码能否替代，把上游 `flagos-ai/FlagGems` 的 `v5.3.5` 标签（`a7620cc191a0b42e040194622c5758b22a7a25dc`）取到独立目录，逐文件比对 SHA256，记录在 `flagfix/source-copy-check.json`：

| 比对 | 数量 |
|---|---|
| 标签内文件 | 2609 |
| 与本机安装一致 | 2559 |
| 内容不同 | 40 |
| 本机缺失 | 10 |

上游标签不能当作匹配的源码副本。40 个不同的文件里包含与 #86 有关的几个：

- `ops/gelu.py`、`fused/geglu.py`、`fused/gelu_and_mul.py`：本机带 `wt-2026-09-10-fix`（#5867）本地补丁，与 FlagFix `gelu-5867` 的 after 快照一致。
- `_ascend/ops/pow.py`：本机带 `wt-2026-09-15-fix`（#5732 及后续）本地补丁，与 `pow-square-ascend` 的 before、after 都不同。
- `utils/libentry.py`：本机缺少标签里新增的“配置编译失败按非候选处理”的兜底，比标签旧。
- `ops/__init__.py`：本机缺少标签里的若干注册项。

`ops/flash_attention_backward.py` 与 `ops/attention.py` 和标签完全一致，短序列 dQ NaN 出的是未改动的上游代码。

## 3. `check-env` 对 Triton 的误报

`flagfix/` 旁边的 `triton-check-env/` 是四条命令的原样输出：

| 文件 | 结果 |
|---|---|
| `01_import_triton_first.txt` | 先 `import triton` 报 `Failed to load the backend extension: torch_npu` |
| `02_metadata_triton.txt` | `importlib.metadata.version("triton")` 报 `PackageNotFoundError` |
| `03_import_torch_npu_then_triton.txt` | 先 `import torch, torch_npu` 后：`3.5.1` |
| `04_triton_distributions.txt` | 没有名字含 triton 的发行包，只有裸包目录 |

所以 `check_env.py` 的回退探测把 Triton 报成未安装。实际版本 3.5.1，与环境锁一致。导入顺序问题交公共工具侧核查。

## 4. 不在本目录的内容

短序列反向 dQ NaN 的固定配置对照与 12-17、12-18 的观测时间线在 #91 的诊断包里：`probes/out/rc2_ascend910_efficient_attention_fix_diag_2026-12-17/`。

## 5. 短序列 dQ NaN 的独立跟踪（2026-12-22）

探针 `probes/ascend910_efficient_attention_bwd_short_seq_track.py`。每个格点是一个新的进程：固定种子 20261211 生成输入，不固定 autotune 配置，记录 `_flash_attn_bwd_dq_fused` 与 `_flash_attn_bwd_dkv` 实际选中的配置、dQ / dK / dV 的有限值数与 NaN 数、首个非有限值的坐标。只用 FlagGems 5.3.5 的函数，B=2、H=4、D=16、非 causal。矩阵是 S = 32 / 48 / 64 / 128 × fp16 / fp32，每格 5 个进程，共 40 个。

两轮，相隔约 28 分钟：

| 轮次 | 开始时间 | 异常进程 | 位置 |
|---|---|---|---|
| 第一轮 | 12:09:42 | **6 / 40** | 全部在 S = 32：fp16 2/5，fp32 4/5 |
| 第二轮 | 12:37:36 | **0 / 40** | 无 |

- S = 48、64、128 在两轮里都是 0/30。
- 第一轮里，异常与选中的 dq kernel 配置对应：S = 32 选 `(128, 64, w8, s3)` 的 3/3 异常，选 `(64, 128, …)` 的 2/2 异常，选 `(64, 64, w4, s3)` 的 1/1 异常；选 `(64, 32, w4, s2)` 的 3/3 与 `(32, 64, w4, s2)` 的 1/1 正常。
- 第二轮里，第一轮出过 NaN 的配置有两个被再次选中并通过：S = 32 fp16 的 `(64, 128, w4, s2)` 2 次正常，fp32 的 `(64, 128, w4, s3)` 1 次正常。fp32 出现最多的 `(128, 64, w8, s3)` 第二轮没有被选中。
- 异常形态六次都相同：dQ 4096 / 4096 全是 NaN，首个非有限值在 `(0, 0, 0, 0)`；dK、dV 全有限，前向正常。第一轮的探针只在三者全有限时才算误差，所以这六次没有 dK、dV 对 fp64 的误差值；第二轮补上了这项，但没有再出现异常。
- 全部有限的进程里，dQ、dK、dV 对 CPU fp64 的最大误差：fp32 不超过 8.9e-7，fp16 不超过 1.0e-3。

结合历史：12 月 17 日夜里未固定配置的 kernel 用例 10 次失败 9 次，固定配置下 S = 16 / 17 / 32 / 48 全部 NaN；18 日上午同一批固定配置有的出 NaN、有的正常，之后全部正常；22 日第一轮只在 S = 32 出，第二轮全部正常。

结论与之前一致：触发条件没有确定，不是“序列长度 + 配置”的确定函数，同一配置在不同时间结果不同。S = 32 出现的次数最多，S ≥ 48 在 22 日的 60 个进程里没有出现，但样本有限，不能当作边界。#93 的固定输入继续沿用，精度阈值不变。

输出：`probes/out/ascend910_efficient_attention_bwd_short_seq_track_2026-12-22.json`（第一轮）与 `..._run2_2026-12-22.json`（第二轮）。

## 6. 路径脱敏与扫描

复审指出归档里保留了执行机的绝对路径。已统一替换为占位符，除此之外内容未改：

| 占位符 | 含义 |
|---|---|
| `<workdir>` | 执行人的工作目录（FlagFix 的安装位置） |
| `<sys.prefix>` | 系统解释器的前缀，共享 site-packages 所在 |
| `<image-build-dir>` | 镜像构建机上安装 FlagGems 的目录 |
| `<home>` | 用户目录 |
| `<loaded-copy>`、`<upstream-src>`、`<upstream-fix-src>` | `square-fix/` 用到的三个隔离副本 |
| `<venv>`、`<wheel>` | `square-fix/` 的可丢弃 venv 与官方 wheel 的位置 |

`flagfix/list.txt` 与三份 `show_*.txt` 原是命令和输出的原样记录，替换后不再逐字节等于原输出。

替换后重新扫描本 PR 的全部文件：没有以 `/root`、`/tmp`、`/workspace`、`/usr/local/python`、`/opt`、`/home` 开头的路径，没有 IPv4 地址、凭据或邮箱；出现的链接主机只有 github.com。`square-fix/` 的新产出从生成时就使用占位符。

`square-fix/README.md` 第 8 节记录了一次隔离失误：一次驱动运行把官方 wheel 临时装进了共享 site-packages，约两分钟后被同一驱动卸载，事后核对无残留。
