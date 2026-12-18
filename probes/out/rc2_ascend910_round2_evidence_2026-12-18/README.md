# RC2 #86 第二轮材料：上游问题最小复现、FlagFix 检索与 Triton 探测证据

关联 issue #86。本目录与 #90（RC2 原始证据）、#91 的诊断包分别存放。全部只用 FlagGems 5.3.5 或工具自身，不经过候选包；只记录，不判定。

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

**阻塞项。** 本机 FlagGems 是镜像构建时从 `file:///workspace/FlagGems` 安装的，该目录在本机不存在，所以没有“与设备实际加载版本一致、含 `src/flag_gems/` 的独立源码副本”可用。已回传版本（5.3.5）和这个阻塞，没有去改共享 site-packages。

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

短序列反向 dQ NaN 的固定配置对照（探针、输出、观测时间线）在 #91 的诊断包里：`probes/out/rc2_ascend910_efficient_attention_fix_diag_2026-12-17/`。
