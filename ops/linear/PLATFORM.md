# linear · 平台绑定

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>ATen 原生组合分解复用（addmm/mm; 双键 AutogradPrivateUse1+PrivateUse1） | [thead-ppu](reports/thead/thead-ppu/README.md)<br>native 委托（AutogradCUDA + CUDA redispatch）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>native 委托（AutogradCUDA + CUDA redispatch） | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现 | — | — | — |
| dtype | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>A1 对原生实测样本 fp16、bf16、fp32；覆盖范围限原件列出的配置。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>实测覆盖fp32 / fp16 / bf16；本记录仅为thead-ppu开发栈<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>FP16、BF16、FP32。来源日志使用 p800-kunlunxin 别名，环境锁对应 p800-kunlunxin-gems5。 | — | — | — |
| shape / 布局 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>测试覆盖5000/5120/4097/1023/3072尾块尺寸及单行、空等边界用例；支持或报错语义按测试记录<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>覆盖范围限已归档三层样例和黄金数据；维度、布局及边界见 P800 报告。 | — | — | — |
| 注册与分发 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>AutogradCUDA；op层命中6次，inference_mode命中0，本C1记录不借用C2基键路径<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>历史 C2 在 CUDA 基键注入 aten::linear；EngineCore 中实际命中。安装包注册键和计数另需回收实机报告。 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>源码样例使用 AutogradCUDA，实际拦截见日志；安装候选的注册与命中另由 #88 真机验证。 | — | — | — |
| 前向 / 反向 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>前向及组合反向通过；PPU (2,4) 与一维 weight(4,) 对照 CPU autograd，输入/权重梯度最大误差2.9802e-8<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>适用梯度和输出最大差异见 framework 原始记录；证据仅覆盖记录中的样例。 | — | — | — |
| Kernel | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>三 dtype 直调及哨兵通过，max_rel_err=0.007812<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'max_rel_err': 0.007812, 'sentinel': 'deterministic+sensitive',… | — | — | — |
| Op | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>注册/精度/反向与回退验证通过；op层拦截6次，inference_mode命中0<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'registered': 'aten::linear@AutogradCUDA', 'intercepted_calls':… | — | — | — |
| Framework | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 2057 / engine总 2178，GPT-2 生成 153 / engine总… | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>bf16 mini FFN（Linear+GELU+Linear）基线/注入 logits_diff=0，top1_match=True<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>真实 vLLM EngineCore 生成窗消费；tiny-Llama 153 次、tiny-GPT-2 153 次；零命中的模型仅提供路由边界。 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'consumer': 'mini FFN (Linear+GELU+Linear, bf16)', 'logits_diff'… | — | — | — |
| 黄金 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>146/146 PASS，worst_rel=7.752e-3<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>&#91;linear:native@cuda:1&#93; 146/146 PASS, worst_rel=7.812e-03 | — | — | — |
| 精度 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>fp16 max_abs=0.00000、rel=0.00000；bf16 max_abs=0.00000、rel=0.00000；fp32 max_ab… | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>146/146 PASS，worst_rel=7.752e-3；黄金实测记录，容差规则见精度分册，未将阈值作为误差<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>tiny-Llama 和 tiny-GPT-2 双跑各两条、每条16个生成 token 逐位一致；未提供局部浮点最大误差。 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>&#91;linear:native@cuda:1&#93; 146/146 PASS, worst_rel=7.812e-03 | — | — | — |
| 性能 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/performance.md)<br>fp16 A1 0.1262 / native 0.1241 ms；bf16 A1 0.1267 / native 0.1242 ms；fp32 A1 0… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>fp16无bias，M=K=N=4096，native列1.0308ms、torch列1.0293ms；warmup20/iters100，同步计时，非全…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/performance.md)<br>引擎生成观测 tiny-Llama baseline 0.2717s / injected 0.3377s，tiny-GPT-2 0.2717s / 0.… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/performance.md)<br>性能数据为已归档调用延迟，不外推全部形状；详见 P800 逐条记录。 | — | — | — |
| 端到端 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 2057 / engine总 2178，GPT-2 生成 153 / engine总… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 mini FFN（Linear+GELU+Linear）基线/注入 logits_diff=0，top1_match=True；…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 153 / worker总 171 次，tiny-GPT-2 生成窗 1… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
| 证据等级 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](reports/thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>PASS | — | — | — |
| 随包发布 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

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
| 注册 key | `AutogradCUDA`（thead 范式, 组合反向） |
| redispatch 键 | **后端键 CUDA**（CompositeExplicitAutograd 落组合分解, 累加序不同 → 半精度分化, bf16 LN 差 0.031 同源实证） |
| 反向 | 组合式（gW / Wᵀg / bias 求和; aten::matmul 组合, 无同键递归） |
| 边界 | inference_mode 零命中（#19.3）; 3D batched no-bias bf16 err 1.5e-5 |

---

### C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- **为什么需要**: 真实 vLLM EngineCore 前向运行在 `torch.inference_mode()`,
  `AutogradCUDA` 注册零命中（known-issues #19.3）→ C2 注入必须用**基键
  CUDA**; 而基键注册后 `linear_ppu` 的同名 CUDA redispatch 重入自身
  （RecursionError, 本栈复现）→ 基键口径使用 `linear_ppu_direct`:
  按 ATen LinearAlgebra 复刻原生分解（常规形态 reshape 2D + `addmm`/`mm`;
  weight 1D → `mv`/`dot`; 末维不匹配 → `matmul(input, weight.t())` 组合,
  同进程注册 ops.matmul 时路由到 matmul 交付, 族行为）。
- **逐位一致实证**: 本栈 torch 2.11.0 真机: 2D/3D/1D 输入/无 bias/
  1D weight 全部与原生逐位一致; C2 引擎内自检 143 次调用
  （A1_LINEAR_SELFCHECK）max|diff|=0.0（含 bf16——tiny-GPT-2 实际运行
  dtype 为 bf16）。
- **边界**: 基键注册覆盖该栈挂在 CUDA 键上的 autocast 粘合
  （autocast_mode.cpp 同键覆盖告警）→ 仅用于 C2 注入子进程（推理消费）;
  生产注册仍 AutogradCUDA。原生 `aten::linear` 为 CompositeImplicitAutograd
  组合（本栈无独立 CUDA kernel）。
- **引擎证据**: `reports/e2e_vllm_c2_thead-ppu-c2.json`（双 consumer
  token 逐位一致 + 命中计数）。


---

### Ascend 910（issue #72, 2026-12-08）

- 环境: Ascend910_9382 / CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 /
  FlagGems 5.3.5 / triton-ascend 3.5.1; C2 profile `ascend910-c2-vllm`
  （采集时物理 chip 2，其他卡被租户占用）。
- 实现: ATen 原生组合分解（addmm/mm）（`kernel/ascend910.py`，公共分解在 `common/ascend_dense.py`）。
- 注册: 双键 **`AutogradPrivateUse1` + `PrivateUse1`**——grad/no_grad 走
  Autograd 键、inference_mode 走基键（`items.dispatch` 真机三口径表）。
- 边界: 非 NPU / 其他 dtype 显式报错; 归约族/gelu 组合路径比厂商 fused
  kernel 慢（见性能分册），精度达标。
- 证据: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)
  · `probes/out/ascend910_dense_p0_probe.json` · `probes/out/ascend910_dense_c2.json`
  · `reports/perf_linear_ascend910.json`；C2：SmolLM2 生成命中 2057 / GPT-2 153。

</details>

<details>
<summary>P800 交付记录（PR #68）</summary>

### 2. p800-kunlunxin（issue #64, 本轮）

> 环境锁定: `flagos-p800-gems5-vllm0202-dev`（check_env 9/9; 环境锁
> p800-kunlunxin-gems5）; `cuda:1` = 物理 XPU2（XPU1 有 KL_XID 历史）。
> 取证: probes/p800_dense_sparse_report.md（PR for issue #65）§2.1/§2.2/§2.4。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（实测拦截 grad/no_grad/aten 直调; inference_mode 零命中 = known-issues #19.3 边界） |
| redispatch 键 | 后端键 CUDA → 组合分解 → 厂商 addmm/mm（与直调逐位一致） |
| 原生精度 | fp16 rel 3.8e-4 / bf16 3.8e-3 / fp32 3.8e-7（含梯度; 2D/3D×bias、非连续、1D 输入、1D weight） |
| **真实落点** | 本栈 F.linear/nn.Linear 被 torch_xmlir 替换为 hydrax 融合路径——**不经过 aten::linear**（torch.ops.aten.linear 直调命中; C2 按 routing boundary 记录, 探针 §2.2） |
| 安装版 FlagGems | 无 `_kunlunxin/ops/linear.py`; `flag_gems.enable()` 后 linear→mm/addmm（autotune=0 容器默认下 K∈(64,256) 非整倍数形状算错、fp16 反向 NaN）→ 不路由 |

</details>
