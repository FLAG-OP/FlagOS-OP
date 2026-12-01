# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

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
