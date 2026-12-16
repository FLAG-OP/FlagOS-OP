# matmul · 平台绑定

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>分形态 dot/mv/mm/bmm 组合复用厂商 GEMM（双键注册） | [thead-ppu](reports/thead/thead-ppu/README.md)<br>native 委托（分形态组合反向）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>native 委托（分形态组合反向） | — | — | — | — |
| dtype | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>A1 对原生实测样本 2d/fp16、2d/fp32、broadcast/fp16、broadcast/fp32；覆盖范围限原件列出的配置。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>实测覆盖fp32 / fp16 / bf16；本记录仅为thead-ppu开发栈<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | — | — | — | — |
| shape / 布局 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>测试覆盖5000/5120/4097/1023/3072尾块尺寸及单行、空等边界用例；支持或报错语义按测试记录<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | — | — | — | — |
| 注册与分发 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>AutogradCUDA；op层命中7次，inference_mode命中0，本C1记录不借用C2基键路径<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>历史 A1 使用 CUDA 设备键直调，注册成功与生成阶段命中分别核对 | — | — | — | — |
| 前向 / 反向 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>前向及分形态组合反向通过；(2,3,4)@(4,)、(4,)@(2,4,5)、(3,4)@(2,4,5) 对照CPU autograd，梯度最大误差4.7…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | — | — | — | — |
| Kernel | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>三 dtype 直调及哨兵通过，max_rel_err=0.007812<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | — | — | — | — |
| Op | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>注册/精度/反向与回退验证通过；op层拦截7次，inference_mode命中0<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | — | — | — | — |
| Framework | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 10，GPT-2 生成 0 / engine总 10。生成… | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>bf16 mini-attention（QK^T/AV）基线/注入 out_diff=0，continuation_match=True<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>两模型的 worker 和生成阶段均为零命中，独立定向探针逐位相等 | — | — | — | — |
| 黄金 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>30/30 PASS，报告 worst=7.692e-3<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | — | — | — | — |
| 精度 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>2d/fp16 max_abs=0.00000、rel=0.00000；2d/fp32 max_abs=0.00000、rel=0.00000；broad… | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>30/30 PASS，报告 worst=7.692e-3；黄金实测记录，容差规则见精度分册，未将阈值作为误差<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>tiny-Llama 与 tiny-GPT-2 的基线、注入 token 序列分别一致，不能据此推断该算子的局部误差 | — | — | — | — |
| 性能 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/performance.md)<br>2d/fp16 A1 0.0658 / native 0.0653 ms；2d/fp32 A1 0.2109 / native 0.2101 ms；bro… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>fp16 M=K=N=4096，native_impl 1.0394ms、native_direct 1.0391ms；warmup20/iters100…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/performance.md)<br>模型级基线 / 注入用时（秒）为 tiny-llama 0.2717 / 0.3377，tiny-gpt2 0.2717 / 0.4448，生成阶段未消费… | — | — | — | — |
| 端到端 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 10，GPT-2 生成 0 / engine总 10。生成… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 mini-attention（QK^T/AV）基线/注入 out_diff=0，continuation_match=True；…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>2026-12-01 复测仅确认路由边界。两模型的 worker 和生成阶段均为零命中，独立定向探针逐位相等 | — | — | — | — |
| 证据等级 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>C2-routing-boundary | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>C2-routing-boundary | — | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](reports/thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>PASS | — | — | — | — |
| 随包发布 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | — | — | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 分形态组合反向） |
| 反向覆盖 | 2D@2D / ND@2D / 2D@ND(广播) / ND@ND 同批 / 批广播求和还原 / 1D reshape |
| Triton GEMM | 不自研——PPU `tl.dot` 精度降级（64³ rel≈7e-4, sdpa §3c）, GEMM 是厂商库强项 |
| 公共目录 | PR #35（P800）/ PR #53（MLU590）在途, 合入按 MERGE.md 七步; PPU 范围不互相推广 |

---

### C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身 → 基键口径使用 `matmul_ppu_direct`:
  按 ATen LinearAlgebra::_matmul_impl 逐条复刻内核分派
  （`_matmul_route`: 1D×1D→dot / 2D×1D→mv / 1D×2D→unsqueeze(0).mm().squeeze_
  / 2D×2D→mm / should_fold 折叠（含 transpose 向、梯度内存优化分支、
  连续性检查）→ mm/mv / 其余广播 → expand+reshape+bmm）。
- **逐位一致实证**: CPU 单测 15 形态矩阵逐位对拍 torch.matmul
  （tests/unit/test_dense_direct_route_cpu.py, CI 常驻）; 本栈真机 2D/3D/
  广播批逐位一致。
- **引擎消费口径**: vLLM 引擎前向（tiny-Llama/tiny-GPT-2）不自然调用
  aten::matmul（注意力经 vendor 后端路由, 线性层走 aten::linear 的
  addmm/mm 分解）→ C2 证据为**引擎内定向消费探针**（A1_ENGINE_PROBE_OPS,
  与 sdpa_math grad probe 同款进程内探针先例）: 真实激活形态、
  baseline/injected 逐位对照; 模型前向消费待具备手工 attention 的
  consumer 模型（如目标模型接入）后补跑。
- **边界**: dot/mv/mm/bmm 均非本批交付集——基键直调无族内交叉计数;
  生产注册仍 AutogradCUDA。


---

### Ascend 910（issue #72, 2026-12-08）

- 环境: Ascend910_9382 / CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 /
  FlagGems 5.3.5 / triton-ascend 3.5.1; C2 profile `ascend910-c2-vllm`
  （采集时物理 chip 2，其他卡被租户占用）。
- 实现: 分形态 dot/mv/mm/bmm 组合（`kernel/ascend910.py`，公共分解在 `common/ascend_dense.py`）。
- 注册: 双键 **`AutogradPrivateUse1` + `PrivateUse1`**——grad/no_grad 走
  Autograd 键、inference_mode 走基键（`items.dispatch` 真机三口径表）。
- 边界: 非 NPU / 其他 dtype 显式报错; 归约族/gelu 组合路径比厂商 fused
  kernel 慢（见性能分册），精度达标。
- 证据: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)
  · `probes/out/ascend910_dense_p0_probe.json` · `probes/out/ascend910_dense_c2.json`
  · `reports/perf_matmul_ascend910.json`；C2-routing-boundary：引擎内定向探针逐位一致；生成窗口 0（注意力走 vendor fused）。

</details>
