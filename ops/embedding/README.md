# embedding · 算子使用与交付

<!-- operator-reports:begin -->
## 公共契约与使用入口

稠密 embedding 前向和 dense backward。

数学与输入语义见 [独立参考实现](reference.py)，调用示例见 [example.py](example.py)，注入接口见 [register.py](register.py)。

输入 dtype、shape、布局、前反向及回退支持按下表各 profile 分别说明。开发验证可在仓库根目录运行 `python3 ops/embedding/example.py <profile>`，发布包的安装与启用方式见 [安装说明](../../docs/installation.md)。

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

## embedding-op: `aten::embedding` P800/Kunlunxin + Cambricon MLU + T-head PPU 实现

> **文档口径（当前交付）**：本 README 只描述当前交付入口；当前硬件平台为
> P800/Kunlunxin、Cambricon MLU590 与 T-head PPU ZW810E。旧的 Ascend910
> 实验仍保留在报告历史中，不作为本页的当前平台结论。`REPORT.md` 是当前
> 验证矩阵的汇总，`PLATFORM.md` 只记录不可直接迁移的平台绑定，`reports/`
> 保存带日期的实验与原始数据。

按 FlagOS-OP 算子模板开发，范围为需求中的**普通稠密 Embedding 查表**：

- forward: 任意 rank indices 的 row gather；
- dense backward；
- FP32 / FP16 / BF16；
- `padding_idx`；
- `scale_grad_by_freq`；
- `sparse=True` forward 按普通查表接受；不扩展稀疏反向。
- 显式排除 EmbeddingBag、稀疏反向、稀疏优化器扩展。

### 一页看全

| 项 | 值 |
|---|---|
| 算子 | `aten::embedding(weight, indices, padding_idx, scale_grad_by_freq, sparse)` |
| 平台 | p800-kunlunxin（torch_xmlir，呈 CUDA）· Cambricon MLU590（torch_mlu）· thead-ppu PPU-ZW810E（CUDA 兼容层，呈 CUDA） |
| 路线 | A1：P800/PPU = `AutogradCUDA`；MLU = `AutogradPrivateUse1` |
| forward 生产实现 | XMLIR/PPU/MLU native `aten::index_select` row gather |
| dense backward | native `aten::embedding_backward`（XPU 缺 scale 补偿；MLU/PPU 原生完整） |
| `scale_grad_by_freq` | per-occurrence inverse-frequency scaling（XPU）+ dense backward；MLU/PPU 原生直通 |
| 验证 | 三平台 kernel 20 forward + 6 backward；黄金 174/174；A1；C1 应用消费者通过 |
| 性能 | P800/PPU 大 shape 与 native embedding 基本持平（0.76-1.00x）；MLU 结果见 [REPORT.md](REPORT.md)；Triton gather 慢 11-171x |

| 平台 | **3 个**：p800-kunlunxin / torch_xmlir；cambricon（MLU590）/ torch_mlu；thead-ppu（PPU ZW810E）/ CUDA 兼容层 |
| 路线 | A1 拦截：P800/PPU = `AutogradCUDA`，MLU = `AutogradPrivateUse1` |
| forward 生产实现 | 三平台均委托 native `aten::index_select` row gather |
| dense backward | native `aten::embedding_backward`（MLU/PPU 原生完整；XPU 缺分支见下） |
| `scale_grad_by_freq` | P800：per-occurrence inverse-frequency 补偿；MLU/PPU：原生实现直接委托 |
| 验证 | 三平台 kernel 20 forward + 6 backward；黄金 174/174 逐位；A1；应用层全绿 |
| 性能 | P800 大 shape 0.89-1.00x native；MLU 0.65-1.12x native；PPU 0.76-0.95x native；Triton gather 慢一个量级 |

### 快速开始

P800/Kunlunxin：

```bash
python3 example.py p800-kunlunxin

python3 script/gen_golden.py
python3 script/check_accuracy.py --impl p800 --device cuda:1
python3 script/bench_perf.py --device cuda:1 \
  --json-out reports/perf_fp16_p800-kunlunxin.json
python3 scripts/perf_compare.py --device p800-kunlunxin
python3 script/bench_dispatch.py --device cuda:1 \
  --json-out reports/dispatch_p800-kunlunxin.json
```

Cambricon MLU（`MLU_VISIBLE_DEVICES=7`，测试卡 `mlu:0`）：

```bash
python3 example.py cambricon

python3 script/check_accuracy.py --impl cambricon --device mlu:0
python3 script/bench_perf.py --device mlu:0 --dtype float16 \
  --json-out reports/perf_fp16_cambricon.json
python3 scripts/perf_run.py --device cambricon --pattern ops.embedding
python3 scripts/perf_compare.py --device cambricon
python3 script/bench_dispatch.py --device mlu:0 \
  --json-out reports/dispatch_cambricon.json
```

T-head PPU ZW810E（测试卡 `cuda:6`，`ppu-smi` 确认 6/7 空闲）：

```bash
python3 example.py thead-ppu
python3 test/kernel_level_tail_thead_ppu.py thead-ppu

python3 script/check_accuracy.py --impl thead-ppu --device cuda:6
python3 script/bench_perf.py --device cuda:6 --dtype float16 \
  --json-out reports/perf_fp16_thead-ppu.json
python3 scripts/perf_run.py --device thead-ppu --pattern ops.embedding
python3 scripts/perf_compare.py --device thead-ppu
python3 script/bench_dispatch.py --device cuda:6 \
  --json-out reports/dispatch_thead-ppu.json
```

平台接入细节见 [reports/cambricon.md](reports/cambricon.md)、
[reports/thead-ppu.md](reports/thead-ppu.md)。

### 实现策略

#### Forward

P800 的 `aten::embedding` native 路径已经非常快。当前实现保留同名 A1
接口，但内部用：

```python
torch.ops.aten.index_select(weight, 0, flat_indices)
```

这避免 A1 注册后的 dispatcher 递归，同时复用 XMLIR 的 native row-gather。

Cambricon MLU 侧同样委托 `aten::index_select`，与 CPU 参考逐位一致
（`kernel/cambricon.py`）。两平台由 [kernel/platform.py](kernel/platform.py)
按 `tensor.device.type` 路由，测试、bench 与 A1 注册共用同一条调用路径。

多 rank indices 先 flatten，再恢复：

```text
(*indices.shape,) -> output.view(*indices.shape, embedding_dim)
```

#### Backward

`scale_grad_by_freq=False`：

```text
aten::embedding_backward
```

**Cambricon MLU：原生 `aten::embedding_backward` 完整**——`padding_idx` 与
`scale_grad_by_freq=True` 都已实现且与 CPU 参考 6/6 组合 `err=0`，因此直接
委托、无任何补偿代码（与 P800 的 XPU 方案形成对照）。

**P800/Kunlunxin** 上 `scale_grad_by_freq=True` 时 XPU native 报：

```text
Check scale_grad_by_freq == false failed
```

因此实现为：

1. 统计非 padding index 频率；
2. 对每个 occurrence 的 grad 乘 `1 / freq[index]`；
3. 再交给 dense backward 求和；
4. 保持 padding 行梯度为 0。

该路径与 CPU `aten::embedding_backward` 语义对齐（仅 P800/XPU 需要；
MLU 直接走原生分支）。

### Triton 实验

`kernel/triton_level.py` 保留一个正确的固定块 Triton gather 探针，但不是
生产路径：

| shape | native | ours/index_select | Triton |
|---|---:|---:|---:|
| 1k×D128 | 0.0358ms | 0.0680ms | 0.2403ms |
| 16k×D128 | 0.0494ms | 0.0514ms | 2.2206ms |
| 131k×D128 | 0.1530ms | 0.1665ms | 16.9373ms |
| 16k×D512 | 0.0548ms | 0.0616ms | 8.7184ms |

结论：XMLIR native row-gather 是当前正确交付选择；Python/Triton 侧重写
不能带来收益。

#### 与 FLAG-OP/gatherFIX 的关系

组织内已有 [FLAG-OP/gatherFIX](https://github.com/FLAG-OP/gatherFIX)。
它修复的是 **Ascend `torch.gather` 非连续 index 越界**（FlagGems issue
#5746）：原 kernel 将非连续 index 当作线性平铺读取，修复引入
stride-aware kernel。

为了避免误用结论，本 PR 将该 stride-aware 算法特化成 P800 embedding
row lookup 并实测（`script/probe_gatherfix.py`）：

| shape | native embedding | ours/index_select | gatherFIX 特化 |
|---|---:|---:|---:|
| 1k×D128 | 0.0386ms | 0.0392ms | 0.4213ms |
| 16k×D128 | 0.0705ms | 0.0738ms | 3.2452ms |
| 131k×D128 | 0.2696ms | 0.3595ms | 22.6192ms |
| 16k×D512 | 0.0636ms | 0.0763ms | 11.3235ms |

结果：正确性 0 error，但该修复是 Ascend correctness fix，不表示 P800
embedding / `index_select` 的 Triton 性能已达 native。生产路径继续使用
XMLIR native row gather。

该结论不等价于：

```text
aten::embedding(dim=0 row lookup)
aten::index_select
P800/Kunlunxin Triton gather 性能已达到 native row-gather
```

本页数字来自当前锁定镜像与组织 gatherFIX 算法的 P800 特化探针；更新版
FlagGems 仍应按环境升级 runbook 重测。

MLU 上同一探针更不具竞争力（fp16，[perf_fp16_cambricon.json](reports/perf_fp16_cambricon.json)）：

| shape | native | ours/index_select | Triton |
|---|---:|---:|---:|
| 1k×D128 | 0.0445ms | 0.0681ms | 0.2995ms |
| 16k×D128 | 0.0451ms | 0.0612ms | 2.3029ms |
| 131k×D128 | 0.0662ms | 0.0819ms | 失败（`grid=65536 > 65535`） |
| 16k×D512 | 0.0617ms | 0.0550ms | 10.5459ms |

即比 native 慢 6.7-171x，且 131k indices 会撞 Triton grid 上限直接 launch
失败——Triton gather 在两平台都只作精度对照。

### FlagOS 框架测试口径

框架/应用验证运行在 FlagOS 算子栈内：

```python
import flag_gems
flag_gems.only_enable(include=["gelu"])  # 消费方 surrounding op 走 FlagGems
```

当前锁定镜像上全量 `flag_gems.enable()` 在该 consumer 上存在非确定性，
因此框架层选择稳定且真实被模型调用的 `gelu` 作为 FlagOS/FlagGems 代表
路径；`aten::embedding` 由本目录 A1 注册接管。

### 边界

- `sparse=True` forward 不改变输出，按 dense lookup 返回；
- `sparse=True` backward / sparse weight grad 显式 `NotImplementedError`；
- 不覆盖 EmbeddingBag；
- 不覆盖稀疏 / fused optimizer；
- weight 仅支持 FP32 / FP16 / BF16；
- indices 支持 int64 / int32；
- CPU profile 仅用于 reference，生产 backend 绑定 XMLIR/CUDA（P800）、
  torch_mlu（cambricon）与 CUDA 兼容层（thead-ppu），由
  [kernel/platform.py](kernel/platform.py) 按设备路由（cuda 双候选按
  栈身份探测）。

</details>
