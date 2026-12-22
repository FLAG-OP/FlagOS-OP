# 平台绑定清单（Platform Binding）— spmm

> 两平台交付: **thead-ppu**（issue #57, 首平台）与 **p800-kunlunxin**
> （issue #66, 本轮新增）。各节记录不可凭直觉搬运的绑定结论; 跨平台移植时
> 逐项重验, 不要把单平台实验结果当成普适行为。可复用（平台无关）:
> `reference.py`（fp64 独立参考）、`goldendata/`（CPU 生成）、`test/` 三层与
> `script/`（`SPMM_PROFILE` / `--profile` 切平台）、A1 注册骨架
> （`register.py`, 自带反向）。

## 1. thead-ppu（issue #57, 首平台）

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, COO 组合反向） |
| 原生缺口 | `cusparseSpMM_bufferSize not implemented`（fp16 稳定/fp32 冷启动不稳定）+ 组合探针 **C++ abort**（returncode -6）——原生不可作生产, 证据见 probes/thead_dense_p0_report.md §三; **C2 锁定栈（torch 2.11.0）同缺口复现**（隔离探针 abort rc=-6, 原始 JSON 见 probes/out/thead_dense_p0_probe_full_c2stack_2026-11-28.json; 与 Torch-FL `addmm.out` compressed → cuSPARSE SpMM 委托路径同源, csrc/aten/sparse_csr_ops.cc @892432b） |
| 累加精度 | fp32 累加后 cast（与 CUDA 稀疏惯例一致; bf16 逐加序噪声实测 0.0625）; 判卷用 **fp64 独立参考 + 5e-2 rel**（乘加放大档） |
| CSR 边界 | 空行→零行 / 重复列索引→值累加（手工构造对拍）/ 无序索引→序无关; CSR `.t()` 返回 CSC（layout 翻转, 测试已对齐）; CSR values/dense 必须 dtype/device 匹配，dense 为 strided，索引 dtype 为 int32/int64 |
| 反向精度 | d_vals 与 dB 的乘加域升 fp32，归约后转回目标 dtype；fp16 大值反例不产生 NaN |
| 宿主绑定 | torch.sparse.mm → `aten::_sparse_mm`; torch.spmm = torch.mm 别名（稠密行为保留, 不注册——op 层 dense_mm_untouched 断言） |

---

## 目标栈训练步与消费方集成

目标栈 `thead-ppu-c2`（Torch 2.11.0）的小型训练步已按算子验收完成。
复现命令及误差、性能和计数见 [REPORT.md](REPORT.md) 与
[原始报告](research/gowalla/train_closure_report.json)。

Torch-FL/FlagScale 的真实 Gowalla 训练归后续消费方集成。已知前置条件
和执行步骤保留在 [集成清单](reports/gowalla-c2-runbook.md)，包括训练入口、
数据与配置版本，以及历史 CSR boxing 提交和报告。2026-11-28 采集时容器
缺少 `torch_fl`/`flagscale`，该历史记录供后续准备环境时核对。

---

## 3. ascend910（issue #74, 2026-12-08）

| 绑定项 | 结论 |
|---|---|
| 注册 key | **双键 `AutogradPrivateUse1` + `PrivateUse1`**（grad/no_grad 走 Autograd 键; inference_mode 的 CSR dispatch 走 `SparseCsrPrivateUse1`，基键未覆盖——训练口径不受影响，如实登记） |
| 原生缺口 | `torch.sparse.mm(CSR)` → `aten::addmm.out` 无 `SparseCsrnpu` kernel; COO → `aten::addmm` NPU 不支持（真机原始错误见 reports/ascend910.md §1） |
| 实现 | index_add 组合 + fp32 累加; rows 用 `searchsorted(crow, arange(nnz), right=True)-1`（与 repeat_interleave 逐位等价, 5.36M nnz 654ms→28ms）; 分块 `SPMM_ASCEND_CHUNK_ELEMS`（默认 64M fp32） |
| 反向 | d_vals/dB 组合; `need_vals/need_dense` 按 autograd 需求跳过半边 |
| 边界 | 非 CSR 输入按 **`CompositeImplicitAutograd`** 原生组合回退（绕开本文件注册，防同键递归；原生结果/错误保持、计数不增）; 混 dtype 显式报错; inference_mode 穿透报原生缺失（训练不依赖） |
| 证据 | `reports/ascend910.md` · `reports/perf_spmm_ascend910.json` · `reports/gowalla_ascend_closure_20261208*.json` |
