# embedding · 平台绑定

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](reports/ascend/ascend910/README.md)<br>CANN index_select 行采集委托；Triton gather 为开发探针路径<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>C2 引擎前向调用原生 index_select，独立于 Triton gather 探针路径 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>原生 index_select 与 embedding_backward 委托<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>原生 index_select 与 embedding_backward 委托 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>原生 row-gather 与反向补偿<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>原生 row-gather 与反向补偿 | [cambricon](reports/cambricon/cambricon/README.md)<br>原生 index_select 与 embedding_backward 委托 | — | — |
| dtype | [ascend910](reports/ascend/ascend910/development.md)<br>已登记性能样本 float16，其他类型支持范围见独立测试<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>真实引擎模型配置 bf16（SmolLM2-135M）；不扩展为全 dtype 算子覆盖。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>已登记性能样本 float16，其他类型支持范围见独立测试<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>已登记性能样本 float16，其他类型支持范围见独立测试<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>本栈复测FP32/FP16/BF16前向20项、反向6项误差0 | [cambricon](reports/cambricon/cambricon/development.md)<br>已登记性能样本 float16，其他类型支持范围见独立测试 | — | — |
| shape / 布局 | [ascend910](reports/ascend/ascend910/development.md)<br>性能样本 num_weights=4096、num_indices=1024、dim=128；完整范围待独立登记<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>性能样本 num_weights=4096、num_indices=1024、dim=128；完整范围待独立登记<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>性能样本 num_weights=4096、num_indices=1024、dim=128；完整范围待独立登记<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/development.md)<br>性能样本 num_weights=4096、num_indices=1024、dim=128；完整范围待独立登记 | — | — |
| 注册与分发 | [ascend910](reports/ascend/ascend910/development.md)<br>2026-09-30 历史 A1 使用 AutogradPrivateUse1；PrivateUse1 的后续 C2 引擎命中属于独立 ascend910…<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>C2 采用 PrivateUse1 推理基键；AutogradPrivateUse1 被 vllm_ascend 预先注册而发生冲突，未用该键完成本引擎试验。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>开发栈算子用 AutogradCUDA，中央 CUDA 基键独立配置。历史探针前者命中 6/7，inference_mode 未命中<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>历史 C2 在 CUDA 基键注入 aten::embedding；EngineCore 中实际命中。安装包注册键和计数另需回收实机报告。 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>源码 A1 按 P800 分发到 AutogradCUDA，历史注册路径 hooked=direct 逐位<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>本栈A1 aten拦截AutogradCUDA+厂商index_select委托 | [cambricon](reports/cambricon/cambricon/development.md)<br>历史A1使用AutogradPrivateUse1，保留backward并避免覆盖PrivateUse1的functorch batch rule | — | — |
| 前向 / 反向 | [ascend910](reports/ascend/ascend910/development.md)<br>性能记录含前向 5 项及反向 2 项，非完整精度验收<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>性能记录含前向 5 项及反向 2 项，非完整精度验收<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>性能记录含前向 5 项及反向 2 项，非完整精度验收<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>本栈6反向，dense/scale_freq梯度差0 | [cambricon](reports/cambricon/cambricon/development.md)<br>性能记录含前向 5 项及反向 2 项，非完整精度验收 | — | — |
| Kernel | [ascend910](reports/ascend/ascend910/test-report.md)<br>✅ 20 前向 + 6 反向 case，err=0.0（委托原生本征精确）<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>✅ 6/6，max_backward_err=0.0（3 dtype × scale 0/1，原生直通）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>历史 P800 前向20/20，FP32/FP16/BF16 误差0；反向6/6，重复索引、padding、频率缩放误差0<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>本栈20前向+6反向，误差0 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>历史前向20/20、反向6/6，err=0；3 dtype与scale_grad_by_freq 0/1，守卫2项通过 | — | — |
| Op | [ascend910](reports/ascend/ascend910/test-report.md)<br>✅ 拦截 5 次 · 注册=直调逐位 · dense/scale_freq 梯度 err=0.0 · sparse bwd 守卫<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>A1 拦截 5 次，注册与直调逐位一致，dense 和频率缩放梯度差为 0，接受稀疏前向并拒绝稀疏反向<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>A1 拦截5次；hooked=direct 逐位，dense/scale/sparse边界通过<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>本栈A1拦截5次，hooked=direct逐位，dense/scale_freq梯度差0 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>历史A1拦截5次，注册与直调逐位一致，dense/scale_grad_by_freq梯度err=0，sparse前向接受、反向拒绝 | — | — |
| Framework | [ascend910](reports/ascend/ascend910/test-report.md)<br>✅ nn.Embedding+TokenMLP 消费: logits diff=0 · top1=1.0 · 续写一致率 1.0<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>EngineCore总97次，init1 + correctness48 + warmup8 + measured40，主进程0，outside_wind… | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>✅ 拦截 8 次；logits diff=0.000e+00；greedy 1.00；两级梯度 diff=0（flag_gems 缺证, 纯 A1 拦截口径）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>真实 vLLM EngineCore 消费 aten::embedding，记录 10 次；默认 embedding 路径。原件未拆分生成窗计数。 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>FlagGems enabled 下 nn.Embedding+MLP，logits和梯度差0，贪心一致率1.00<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>random-qwen3-tiny 真实vLLM双跑，embedding命中19，生成输出一致 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>历史 mini-decoder bf16，4 prompts×48 tokens；拦截8次、logits diff=0、greedy=1.00、embed… | — | — |
| 黄金 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>2026-09-30 历史黄金 350 PASS，data 本地生成；不据此推断当前候选栈通过<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>✅ 174/174，worst=0.000e+00（--impl thead-ppu，逐位判据）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>174/174，worst=0<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>本栈174/174，worst=0 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>历史 cambricon/triton/native/torch 四实现黄金174/174，worst=0，逐位判据 | — | — |
| 精度 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>历史 kernel 20 前向与6反向 err=0，op 注册与直调逐位一致，dense/scale_freq 梯度 err=0<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>6条prompt各8生成token逐位一致；93个可比prompt token logprob最大差和均差均0。 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>174/174，worst=0（逐位）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>固定 prompt_ids=&#91;1,5,6,7&#93;、seed=20260823，8个生成 token 逐位一致；局部浮点误差未记录。 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>历史三 dtype 前向20项与反向6项误差0，黄金174/174<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>本栈三dtype前反向与黄金逐位对齐 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>174/174，worst=0（逐位） | — | — |
| 性能 | [ascend910](reports/ascend/ascend910/performance.md)<br>fp16 small_1k_d128：ours 0.0813 ms，native 0.0805 ms；含完成守卫，非全形状提速声明<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/performance.md)<br>生成墙钟中位数 baseline0.2271s/inject0.2143s，比0.9436；warmup1+repeats5。模型级同链门禁，不能视为算子… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>fp16 small_1k_d128：ours 0.0286 ms，native 0.0239 ms；含完成守卫，非全形状提速声明<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/performance.md)<br>历史双跑全流程 elapsed_s baseline 40.778 / injected 41.277；包括引擎初始化，缺重复采样，不作为算子延迟或加速比。 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>fp16 small_1k_d128：ours 0.068 ms，native 0.0358 ms；含完成守卫，非全形状提速声明<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/performance.md)<br>共享vLLM双跑 baseline22.9891秒、注入26.5759秒；两算子联合注入，不能归因为embedding单算子性能 | [cambricon](reports/cambricon/cambricon/performance.md)<br>fp16 small_1k_d128：ours 0.0681 ms，native 0.0445 ms；含完成守卫，非全形状提速声明 | — | — |
| 端到端 | [ascend910](reports/ascend/ascend910/e2e.md)<br>2026-09-30 历史 nn.Embedding+TokenMLP 最小消费者，logits diff=0、top1=1.0、续写一致率1.0；无本环…<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>2026-10-31真实引擎双跑，correctness48/measured40次消费，6/6 prompt token一致；任务 38 已按单请求范围… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>最小消费者范围。✅ 拦截 8 次；logits diff=0.000e+00；greedy 1.00；两级梯度 diff=0（flag_gems 缺证,…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>2026-10-28 tiny-Llama EngineCore 记录命中 10 次，8个生成 token 与同路径基线逐位一致；原件未拆分预热和生成窗计数。 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>nn.Embedding+MLP 最小消费者基线/注入对照，logits与梯度差0，贪心一致率1.00；不含本栈真实引擎<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>真实 vLLM 双跑 2026-10-29（random-qwen3-tiny），输出逐位一致，embedding 命中 19 | [cambricon](reports/cambricon/cambricon/e2e.md)<br>历史mini-decoder最小消费者，注入8次，logits与两级梯度diff=0，greedy=1.00；非真实引擎，未证明当前安装候选栈 | — | — |
| 证据等级 | [ascend910](reports/ascend/ascend910/e2e.md)<br>C1<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>C1<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C2 | [cambricon](reports/cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | [ascend910](reports/ascend/ascend910/README.md)<br>未声明<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](reports/thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未声明<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>未声明 | [cambricon](reports/cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | [ascend910](reports/ascend/ascend910/README.md)<br>候选实测，尚未批准<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>安装候选 ascend910 的补充证据 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | [cambricon](reports/cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 平台绑定清单（Platform Binding）— embedding

> 当前交付包含四个平台：**p800-kunlunxin**（厂商委托同构，
> gatherFIX 探针见 reports/）、**cambricon**（MLU590，Autograd key
> 注册——见 reports/cambricon.md §4）、**thead-ppu**（平头哥 PPU
> ZW810E，CUDA 兼容层——见 reports/thead-ppu.md）与 **ascend910**
> （C2：真实 vLLM-Ascend 前向命中 `aten::embedding` 97 次，2026-10-31
> 复跑 @ `1dc1d8c`，验收状态 complete-pending-review（待审阅）——见 §2
> 与 `reports/c2_ascend910.md`；C0/C1 三层/黄金为 2026-09-30 历史记录）。
> 口径与 `ops/catalog.yaml` / `ops/README.md` / `REPORT.md` 一致（issue #38）。
> 本文件记录不可凭直觉搬运的绑定结论；跨平台移植时逐项重验，不要把
> 单平台实验结果当成普适行为。

### 1. 可直接复用（平台无关）

| 内容 | 位置 |
|---|---|
| fp32 语义参考 | `reference.py` |
| 黄金规格与数据 | `goldendata/`（CPU 生成，天然跨平台） |
| 平台 facade（按张量设备路由） | `kernel/platform.py` |
| 三层测试、性能脚本 | `test/`、`script/`（`EMBEDDING_PROFILE` 切平台） |
| A1 autograd.Function 包装 | `register.py`（`_BACKENDS` 选择器 + `_DEVICE_PROBE` 守卫） |

### 2. ascend910 绑定（C2 归属 profile `ascend910-c2-vllm`，C0/C1 为历史实验）

> **C2 证据（issue #38，2026-10-31 复跑 @ `1dc1d8c`，profile
> `ascend910-c2-vllm`；2026-11-01 判定器修复后离线重判仍
> complete-pending-review / exit 0，见
> [reports/c2_ascend910/acceptance_redecide.json](reports/c2_ascend910/acceptance_redecide.json)）**：真实 vLLM-Ascend
> 双跑，EngineCore 前向命中 `aten::embedding` **97 次** = 1 次引擎初始化
> dummy/profile 前向（`skip_attn`，仍执行 embed_tokens）+ 48 次 correctness
> 前向（6 prompt × 8）+ 8 次 warmup + 40 次 measured（阶段归因自洽），
> token_ids 与基线**逐位一致**（C1 恒等 6/6、prompt logprob 0.0），
> 性能门禁 inject/baseline 中位数比 0.94 OK，主进程/辅助进程 0 命中
> （按 pid 角色标注，防串算）；验收状态 complete-pending-review（待审阅）。
> 见 [reports/c2_ascend910.md](reports/c2_ascend910.md)。
> 下表绑定结论来自 2026-09-30 的 C0/C1 实验（dev profile `ascend910`
> 历史范围），移植时逐项重验。

| 绑定项 | 实测结论 |
|---|---|
| A1 拦截 key | 训练/autograd 路径 **AutogradPrivateUse1**（`PrivateUse1` 在 autograd 路径被 vllm_ascend 注册冲突拒绝）；**推理（no_grad）路径 dispatch 到 PrivateUse1**——C2 引擎证据即用此 key 实证命中（两者按路径区分，见 reports/c2_ascend910.md §4） |
| aten 签名坑 | `aten::embedding_dense_backward` **5 参无 sparse**（与 Python 层 6 参不同） |
| autograd.Function | staticmethod 读模块全局 → `register_a1` 里 `global` 全部三变量（PLATFORM/embedding/embedding_backward） |
| 同步 API | `torch.npu.synchronize`（非 cuda）；`kernel/platform.py::synchronize` 已平台化 |
| 性能 | 委托=包装开销 0.62-0.99x native；Triton gather 探针 18-69x 慢（P800 结论在 Ascend 复现——embedding 是带宽型，自研 Triton 无优势） |

### 3. p800-kunlunxin 绑定

- XMLIR 将 XPU 呈现为 **CUDA 张量**（device.type=="cuda"），dispatch
  key 为 AutogradCUDA
- gatherFIX 探针结论见 `reports/`（正确性 0 error；特化比 native 慢
  10.9-177.9x——与 ascend910 的 Triton 探针结论一致）

### 4. cambricon（MLU590）绑定

- **Autograd key** 注册（与 configs/devices/cambricon.yaml 的
  PrivateUse1 不同）：embedding 带 autograd 的 A1 交付须注册 Autograd
  key 才能携带自带 backward；两个 key 实测都能命中，取 Autograd key
  以免覆盖 functorch 的 PrivateUse1 batch rule（reports/cambricon.md §4）
- 与 ascend910 同为 AutogradPrivateUse1 时：单机双 NPU+MLU 场景须
  `EMBEDDING_PROFILE` 显式指定平台（`_backend_for` 的 platform 参数
  优先于 dispatch_key 推断）

### 5. thead-ppu（PPU ZW810E）绑定

- PPU torch 经 **CUDA 兼容层**直曝 `cuda:N` 张量——与 XMLIR 伪装 CUDA
  同 device.type，`kernel/platform.py::_cuda_impl` 按栈身份路由：
  `torch_xmlir` 可导入 → p800；设备名含 `PPU` → thead；进程级缓存
  （T1 教训: 无缓存 find_spec 路由 80-100µs/调用）。`register.py`
  `_cuda_backend` 同款。
- A1 拦截 key = **AutogradCUDA**（probes/thead_first_probe.py 实测
  6/7 命中; 唯一零命中 inference_mode = known-issues #19 Autograd 键
  通病, 与 p800/T1-sdpa 同结论）。
- 中央 YAML 分层（PR36 条目 2 取证, 2026-10-25）:
  `configs/devices/thead-ppu.yaml` 的 `dispatch_key: CUDA` 是**中央 A1 基键**,
  与本节 `AutogradCUDA` 分层并存（同 cambricon.yaml=`PrivateUse1` /
  本地 `AutogradPrivateUse1` 的分层, 见 reports/cambricon.md §4）。中央消费点
  （`tests/framework_level/_harness.py` → `A1_DISPATCH_KEY` →
  `injection/sitecustomize.py`, 另有 `scripts/intake_validate.py`、
  `scripts/bench_dispatch.py`、`tests/op_level/test_a1.py`）实测基键在
  grad/no_grad/inference_mode 三口径各拦 1 次, 而 `AutogradCUDA` 在
  inference_mode 零命中（known-issues #19.3）——复现
  `python3 scripts/smoke_dispatch_key.py`; 取证表见 `ops/sdpa/PLATFORM.md` §3c-1。
- 设备编号口径（PR36 条目 3 取证, 2026-10-25）: 本地 `_profile.py` 的 `cuda:6`
  与中央 YAML `device.torch_device: cuda:6`、`visible_devices: "6,7"` 同取
  **物理卡号**——kernel / op / framework 三层都落在物理卡 6（中央 vLLM harness
  用 6,7, 其子进程逻辑 0/1 = 物理 6/7）。全仓只有三处写 `CUDA_VISIBLE_DEVICES`,
  且被重映射的 `_vllm_runner.py` 子进程不读 `torch_device`；换算规则与实测见
  `ops/sdpa/PLATFORM.md` §3c-2。`EMBEDDING_TEST_DEVICE` 的覆盖值同样按物理卡号理解。
- **原生 `embedding_backward` 完整**（`padding_idx` 与
  `scale_grad_by_freq=True` 直通, fp16 err 6.1e-5~1.2e-4 累加序噪声）
  ——与 cambricon 同型零补偿；若未来栈升级出现 p800 式
  `Check scale_grad_by_freq == false failed`，回退 p800 的
  inverse-frequency 补偿（p800_kunlunxin.py 已有）。
- forward native `embedding`/`index_select` vs CPU 官方**逐位 err=0**
  （3 dtype × padding 全组合）。
- 同步 API：`torch.cuda.synchronize`（CUDA 兼容层提供），
  `kernel/platform.py::synchronize` cuda 分支直接覆盖。
- 测试尾块维口径：§2d 的 3072/5000/5120 对 embedding 取 gather 长度维
  （#15a 尾块 masked-load 归约陷阱不适用——gather 无归约）。
- dev 栈无 flag_gems：framework_level 跳过 FlagOS 栈门禁（纯 A1 拦截
  口径）；`run.py --consistency`/Triton gather 对比结构性缺证（同 T1
  sdpa 报告 §6.11）。

### 6. 新平台接入

按 `MERGE.md` 七步走；kernel 层实现 `embedding`/`embedding_backward`
+ `PLATFORM` + `_DEVICE_PROBE` 四件即可并入 `_BACKENDS`。

</details>
