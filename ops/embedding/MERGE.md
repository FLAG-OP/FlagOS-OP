# embedding · 多平台合入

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

## 多平台合并流程（MERGE）— embedding

> 新平台实现合入本目录的固定流程。范式实证：ascend910（PR#11）→
> cambricon（PR#9 rebase 合入）→ thead-ppu（T2, PPU ZW810E）。核心原则：
> **黄金/测试/注册链复用，只写 kernel 本体**。

### 七步流程

1. **黄金复用**：`goldendata/` 平台无关（CPU 生成），新平台直接跑
   `script/check_accuracy.py`——不过黄金不谈合并
2. **kernel 本体**：`kernel/<platform>.py` 四件套——`embedding` /
   `embedding_backward` / `PLATFORM` / `_DEVICE_PROBE`（注册守卫
   能力探测）
3. **facade 注册**：`kernel/platform.py` 三处——`_BACKENDS` 设备
   映射、`DISPATCH_KEYS`、`synchronize` 分支
4. **register 选择器**：`register.py` 的 `_BACKENDS` dict 加一行；
   dispatch_key 冲突时（如 npu/mlu 同为 AutogradPrivateUse1）依赖
   `platform=` 显式参数
5. **_profile 探测链**：`_profile.py` 加 try-import 段（顺序与 sdpa
   对齐：mlu → xmlir → npu → cpu）
6. **三层验证**：`EMBEDDING_PROFILE=<platform>` 跑 kernel/op/framework
   三层 + `example.py` 一键
7. **文档同步**：README/REPORT 平台列、reports/ 增量、本文件与
   PLATFORM.md 绑定项、CHANGELOG

### 合并冲突解决范式（PR#9 rebase 实证）

- 文档冲突：双方内容**并列**（验证矩阵按平台列拆行），不删任何一方
- 代码冲突：统一采 **platform facade** 新范式（旧 `_load_backend` /
  裸 `from kernel import` 全部迁移）
- rebase 后必须：本机全链回归 + `ops/test_packaging.py`（多算子
  同进程）双绿才可合并

### 验证矩阵终态（四平台）

| 层 | 命令 | 结果 |
|---|---|---|
| kernel（ascend910） | `EMBEDDING_PROFILE=ascend910 python3 test/kernel_level.py` | 20 前向+6 反向 err=0.0 |
| op（ascend910） | `test/op_level.py` | 拦截 5 次·逐位·梯度 err=0.0 |
| kernel/op/应用（p800） | 同上 | 20/20+6/6 err=0；A1 拦截 5 次 |
| kernel/op/应用（cambricon） | `EMBEDDING_PROFILE=cambricon ...` | 见 reports/cambricon.md |
| kernel/tail/op/应用（thead-ppu） | `example.py thead-ppu` + `test/kernel_level_tail_thead_ppu.py` | 20/20+6/6+37/37 err=0；黄金 174/174；A1 拦截 5 次；见 reports/thead-ppu.md |
| 包化共存 | `python3 ops/test_packaging.py` | 16 算子导入+双注册+消费 全绿 |

### cuda 双候选路由（XMLIR / PPU）

p800 与 thead-ppu 同为 device.type=="cuda" + AutogradCUDA——
`kernel/platform.py::_cuda_impl` 与 `register.py::_cuda_backend` 按栈
身份路由（torch_xmlir 优先, 再 PPU 设备名），进程级缓存。新平台若同样
伪装 CUDA，扩展该探测链而非改 `_BACKENDS` 静态表。

</details>
