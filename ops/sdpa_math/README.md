# sdpa_math · 算子使用与交付

<!-- operator-reports:begin -->
## 公共契约与使用入口

私有 SDPA math 后端，同时返回完整概率图。

数学与输入语义见 [独立参考实现](reference.py)，调用示例见 [example.py](example.py)，注入接口见 [register.py](register.py)。

输入 dtype、shape、布局、前反向及回退支持按下表各 profile 分别说明。开发验证可在仓库根目录运行 `python3 ops/sdpa_math/example.py <profile>`，发布包的安装与启用方式见 [安装说明](../../docs/installation.md)。

## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](reports/ascend/ascend910/README.md)<br>Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBacken…<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBacken… | [thead-ppu](reports/thead/thead-ppu/README.md)<br>flash/efficient 分流 O/LSE 加 exact-P 重建<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>历史 C2 使用 torch_level ATen 组合（SDPA_MATH_IMPL=torch）；dev fast 路径独立记录 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800） | — | — | — |
| dtype | [ascend910](reports/ascend/ascend910/development.md)<br>fp32 / fp16 / bf16；按本 profile 实现选择原生或组合回退，边界见三方对照与52组直测<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>模型配置 bf16；另有主进程 fp16 math 探针，探针不能替代模型消费。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>fp32 / fp16 / bf16；按本 profile 实现选择原生或组合回退，边界见三方对照与52组直测<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>历史测试表列出 bf16；具体方向、布局和容差见定位章节，不外推所有输入<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>独立梯度复核记录为bf16，不外推其他dtype | — | — | — |
| shape / 布局 | [ascend910](reports/ascend/ascend910/development.md)<br>NPU 直测覆盖 16 种形状，每种 3 个 dtype，另测全遮蔽、哨兵、dropout 和错误路径<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>尾部直测覆盖 3072、5000、5120、5000×5001 及长度 4096 的浮点掩码<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>C1消费者为4层D128、GQA8/2、FFN256、vocab1024；前向B1/S256、B2/S128，训练B1/S128，生成B1/S96<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>真实prefill采样 qlen6、heads4、kv_heads2、head_size64、causal；概率形状&#91;1,4,6,6&#93; | — | — | — |
| 注册与分发 | [ascend910](reports/ascend/ascend910/development.md)<br>开发栈 A1 拦截键为 AutogradPrivateUse1，真实引擎的验证另归独立环境<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>FLAGOS_SDPA_MATH_ATTN=1 指定引擎 attention 补丁，inject显式FLAGOS_A1_IMPL=torch；FlagGe… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>历史首测 AutogradCUDA 命中 6/7，inference_mode 未命中，单 CUDA 键命中 7/7 但有反向警告<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>历史 C2 使用 CUDA 成对 key 和 SDPA_MATH_IMPL=torch；显式 MATH 路径消费。thead_fast_level 不在此… | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>2026-10-01 P800复验使用 AutogradCUDA+CUDA 成对注册，22/22 Op项通过<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>gems5复测A1厂商O/LSE+exact-P路径，框架harness显式选择impl=p800 | — | — | — |
| 前向 / 反向 | [ascend910](reports/ascend/ascend910/development.md)<br>NPU 输出与概率消费者的梯度误差分别为 4.3e-7 和 7.5e-8<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>Op 层含 6 组梯度检查，应用层梯度最大绝对差为 0<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>P800 fp16 causal GQA 的 dO+dP fused backward 对 native 最大差3.91e-3，另含6组fp64 grad…<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>bf16对CPU float64 native math，dQ/dK/dV最大绝对差0.007492/0.011343/0.016317；独立梯度样本 | — | — | — |
| Kernel | [ascend910](reports/ascend/ascend910/test-report.md)<br>历史直测包含 16 种形状、3 种 dtype 及全遮蔽、哨兵、dropout、错误路径，共 52 组<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>直测 52/52，bf16 最大误差 3.9e-3，另有尾部形状直测 47/47<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS：52 组（16 shape × 3 dtype + 全遮蔽/哨兵/dropout/错误路径）×4 profile<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>本栈52case，O最大误差1.95e-3、P 3.91e-3，哨兵/dropout/错误路径通过 | — | — | — |
| Op | [ascend910](reports/ascend/ascend910/test-report.md)<br>NPU 注册路径与原生基线误差 3.58e-7，输出与概率两类消费者的梯度均有对照<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>开发栈 Op 检查 21/21，拦截 3822 次，含 6 组 gradcheck<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS：22 项（四模式拦截 · 注册=直调逐位 · P800 fused backward · gradcheck · F.sdpa(MATH)）<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>本栈22项，含6组gradcheck、F.sdpa(MATH)拦截、fused backward | — | — | — |
| Framework | [ascend910](reports/ascend/ascend910/test-report.md)<br>NPU mini-decoder 消费方命中 21 次，logits 最大绝对差 1.86e-8，贪心序列 8/8 步一致<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>同MATH路径EngineCore 2880次=correctness1440+warmup240+measured1200；主进程probe1独立，不混… | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>开发栈应用层 8/8，拦截 21 次，logits 和梯度最大绝对差为 0<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>真实 vLLM EngineCore 消费 aten::_scaled_dot_product_attention_math，记录 20 次；双方显式固定… | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS：8-9 项（mini-decoder + 概率图消费者双跑）<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>真实vLLM prefill消费8次，总计数9；另记8次profiling_fake_meta回退，输出匹配 | — | — | — |
| 黄金 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>175/175，worst abs=3.906e-3（bf16）<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>175/175，worst abs=1.050e-2（bf16）；fp32 回退 torch<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>175/175，worst abs=3.906e-3（bf16）；fp32/mask/dropout 回退<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>本栈175/175，worst=3.906e-3 | — | — | — |
| 精度 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>175/175，worst abs=3.906e-3（bf16）<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>同MATH路径6/6 prompt生成token逐位一致；93个prompt token logprob最大差0.169592、均差0.021703 na… | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>175/175，worst abs=1.050e-2（bf16）；fp32 回退 torch<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>固定 prompt_ids=&#91;1,5,6,7&#93;、seed=20260823，8个生成 token 逐位一致；局部浮点误差未记录。 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>175/175，worst abs=3.906e-3（bf16）；fp32/mask/dropout 回退<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>独立bf16样本对CPU float64参考，O/P最大绝对差0.007622/0.009923；近零O相对差1.70466，不能只按最大相对差推断失败 | — | — | — |
| 性能 | [ascend910](reports/ascend/ascend910/performance.md)<br>历史基线；ops.sdpa_math.reference=0.891694 ms（2026-09-30T06:54:03.649727+00:00）；op…<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/performance.md)<br>同MATH路径inject/baseline_math中位比1.0634；相对原生融合注意力inject/baseline=1.2876。warmup1+… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>历史基线；ops.sdpa_math.native=0.78066 ms（2026-10-24T09:27:30.888496+00:00）；ops.sd…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/performance.md)<br>历史双跑全流程 elapsed_s baseline 54.506 / injected 53.405；包括引擎初始化，缺重复采样，不作为算子延迟或加速比。 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.sdpa_math.native=1.03468 ms（2026-10-01T13:19:04.750914+00:00）；ops.sd…<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/performance.md)<br>共享引擎baseline22.9891秒、注入26.5759秒；联合embedding注入，非sdpa_math独立加速比 | — | — | — |
| 端到端 | [ascend910](reports/ascend/ascend910/e2e.md)<br>最小消费者 NPU 双跑，概率图最大绝对差 2.98e-8，全权重梯度最大绝对差 1.75e-10<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>2026-10-31真实引擎三跑，同MATH路径token6/6一致；correctness1440/measured1200次消费；任务 38 已按单请… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>最小消费者 8/8，拦截 21 次，开发环境缺 FlagGems，跨层一致性单列缺证<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>2026-10-28 tiny-Llama EngineCore 记录命中 20 次，8个生成 token 与同路径基线逐位一致；原件未拆分预热和生成窗计数。 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>FlagGems GELU+A1的4层mini-LLM，拦截936次，logits差0.015625，top1=0.99375，8步贪心一致；训练梯度对照通过<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>真实 vLLM 双跑 2026-10-29（random-qwen3-tiny），输出逐位一致，sdpa_math 真实 prefill 消费 8 | — | — | — |
| 证据等级 | [ascend910](reports/ascend/ascend910/e2e.md)<br>C1<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>C1<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C2 | — | — | — |
| 验收 / 审阅 | [ascend910](reports/ascend/ascend910/README.md)<br>未声明<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](reports/thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未声明<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>未声明 | — | — | — |
| 随包发布 | [ascend910](reports/ascend/ascend910/README.md)<br>候选实测，尚未批准<br><br>[ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>安装候选 ascend910 的补充证据 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准<br><br>[p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## sdpa_math-op: `aten::_scaled_dot_product_attention_math`（SDPA math 后端 + 概率图）

> **文档口径**：README 负责入口和当前结论摘要，`REPORT.md` 负责当前验证矩阵，
> `PLATFORM.md` 负责不可迁移的平台绑定，`reports/` 保存带日期的实验记录与原始数据。
> 当前为三个硬件交付（Ascend910、P800、thead-ppu）加 CPU ATen 对照；CPU 不计作硬件平台。

按 [FlagOS-OP](https://github.com/FLAG-OP/FlagOS-OP) 算子模板开发，
复用同一语义参考、黄金数据、三层测试与 A1 注册链。

### 一页看全

| 项 | 值 |
|---|---|
| 算子 | `aten::_scaled_dot_product_attention_math`（torch SDPA 的 **math 后端**，`CompositeImplicitAutograd`） |
| 语义 | `softmax(QKᵀ·scale + mask)` 双输出：`(out, attn_probs)` · GQA · causal · bool/float mask · dropout 双规则 · fp32 内部（fp64 保持；P800 半精度 fast path 见下） |
| 路线 | **A1** aten 拦截（成对注册 `Autograd*` + 纯设备键），旧业务代码零改动 |
| 平台 | **硬件交付**：ascend910（自研 Triton）· p800-kunlunxin（vendor O/LSE + exact-P）· thead-ppu（flash/efficient 分流 + exact-P）；**CPU**：ATen 对照 |
| 验证 | kernel 52 组 ×4 profile · 黄金 **175/175** · 原生 131/131（44 bool 跳过）· op 22 项 · 应用 8-9 项 · FlagOS E2E ✅（p800 · C1；thead 缺 flag_gems，C2 #37） |
| NPU 性能（fp16，vs 同为"返回 out+P"的原生 math） | prefill1k D64 **1.22x** · 1k D128 **1.29x** · 2k D128 **2.03x** · GQA **1.67x** · decode **1.17x** · tail100 **1.16x** |
| CPU 性能（fp32，同口径） | 1.05-1.40x（6 形状全过） |
| P800 性能（fp16，同口径） | direct **1.46-2.21x** native；A1 **1.31-2.17x** |

### 快速开始

```bash
python3 example.py ascend910          # 三层一键（kernel/op/framework）
python3 example.py cpu
python3 example.py p800-kunlunxin
python3 example.py thead-ppu

python3 test/kernel_level.py ascend910
python3 test/op_level.py ascend910
python3 test/framework_level.py ascend910

# 黄金（CPU 生成一次，跨平台复用）
python3 script/gen_golden.py
python3 script/check_accuracy.py --impl triton   --device npu:0
python3 script/check_accuracy.py --impl p800     --device cuda:1
python3 script/check_accuracy.py --impl thead    --device cuda:6
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl native   --device npu:0   # 原生对照

python3 script/bench_perf.py --device npu:0 --register \
  --json-out reports/perf_ascend910.json
python3 script/bench_perf.py --device cuda:1 --register \
  --json-out reports/perf_p800-kunlunxin.json
python3 script/bench_perf.py --device cuda:6 --register \
  --json-out reports/perf_thead-ppu.json
python3 script/bench_f_context.py --device cuda:1 \
  --json-out reports/perf_f_context_p800-kunlunxin.json  # no-P 参考列
python3 script/e2e_flagos.py --device cuda:1 --dtype bfloat16
python3 probes/native_semantics.py ascend910     # native 语义证据表
python3 probes/thead_first_probe.py              # thead 首测证据
```

### 语义要点（`reference.py` 顶注 + `probes/native_semantics.py` 实测）

1. **双输出**: `(out, attn_probs)`，`attn_probs = (B, Hq, Sq, Skv)` 是
   注意力概率图——蒸馏/熵正则类消费方会用它，backward 必须支持
   `dprobs` 通路（`register.py` 的 autograd.Function 两路梯度）。
2. **dropout 两条 native 规则**（最容易抄错）:
   - **显式 `dropout_mask`**: `keep=(mask!=0)`（幅值被忽略），`p=0` 时
     掩码**完全被忽略**；返回 `P = softmax⊙keep`（**不带** `1/(1-p)`），
     `out = (softmax⊙keep/(1-p))@V` → **`out ≠ P@V`**；
   - **随机路径**（`F.sdpa` 唯一会走的形态）: `P = softmax⊙keep/(1-p)`、
     `out = P@V`（自洽）。
   两条路径在 `register.py` 统一落地（impl 一律以 `dropout_p=0` 调用），
   反向复用同一张 keep → 完全确定。
3. **`F.sdpa` 到达本算子的形态**: bool mask 已被 dispatcher 转成
   float32 `-inf` 加性、`dropout_mask` 恒为 `None`、`scale/enable_gqa`
   走 kwargs；**NPU 上 `F.sdpa` 被 torch_npu 路由到融合注意力、命中数
   = 0** → NPU 消费方只能直调 `torch.ops`（`framework_level.py` 即此）。
4. **唯一有意分歧**: `bool attn_mask` **直调**按 0/1 加性怪癖，与
   `F.sdpa` 的 `-inf` 遮蔽不一致；本实现按遮蔽（对齐 `F.sdpa`），
   `check_accuracy --impl native` 对 44 组 bool 用例跳过并注明。
5. **冲突与边界**: `causal + attn_mask`（bool/float 皆然）报
   `Explicit attn_mask should not be set...`；全 `-inf` 行 → `P=0、out=0`
   （不是 NaN）；`enable_gqa` 要求 `Hq % Hkv == 0`。

### 目录要点

```
sdpa_math/
├── __init__.py              # 包化入口：from ops.sdpa_math import register_a1
├── reference.py              # CPU 语义参考（判卷标准，含 dropout 双规则顶注）
├── register.py               # A1 成对注册 + autograd.Function（dout/dprobs 两路）
├── _profile.py               # ascend910 / p800-kunlunxin / thead-ppu / cpu 本地 profile
├── kernel/
│   ├── triton_level.py       # 两段式 _probs_kernel + _pv_kernel（NPU）
│   ├── p800_fast_level.py    # vendor O/LSE + exact-P（P800 fast path）
│   ├── thead_fast_level.py   # flash/efficient 分流 O/LSE + exact-P（thead fast path）
│   └── torch_level.py        # ATen 组合（独立写法，非 reference 转发）
├── test/                     # kernel / op / framework 三层 + thead tail 覆盖
├── goldendata/               # 声明式 175 组黄金（inputs_spec.yaml）
├── script/                   # gen_golden / accuracy / perf / F-context / FlagOS E2E
├── probes/native_semantics.py# native 语义证据（schema/参数形态/dropout 表/注册键）
│   thead_first_probe.py      # thead 首测（exact-P / LSE pad / dispatch key）
└── reports/                  # development / test-report / accuracy / performance / thead-ppu
```

### P800 / Kunlunxin 路线

P800 生产实现选择 `p800_fast_level.sdpa_math_p800_fast`：

```text
A1 AutogradCUDA + CUDA 成对注册
    ↓
aten::_scaled_dot_product_efficient_attention → output + LSE
QKᵀ → exp(scale·QKᵀ - LSE) → full P
return (output, P)
```

本算子必须 materialize 第二输出 `P`，不能直接替换为 efficient attention。
fast path 只在 fp16/bf16、无 mask、无 dropout 时启用；fp32、mask、dropout
与 direct-autograd 场景回退 `torch_level`。P800 实测 direct
**1.46-2.21x** native，A1 **1.31-2.17x**。

`script/bench_f_context.py` 另提供 no-P `F.sdpa` 参考列：P800 fp16 下
exact-contract math 约慢 **1.98-4.46x**。这不是同输出结论，因为 `F.sdpa`
不返回 `P`、也不物化概率图；它说明后续 P800 内部融合有机会继续压缩
QK/GQA expansion/mask/P 写出，但受“必须写全量 P”限制，不应以
no-P FlashAttention 作为可达目标。源码级 exact-P Triton 双 pass 目前会触发
XMLIR pointer-state rewrite 限制，故先采用 vendor LSE 组合。

框架层运行在 FlagOS 算子栈内：

```python
import flag_gems
flag_gems.only_enable(include=["gelu"])
```

锁定镜像上全量 `flag_gems.enable()` 非确定，因此选择稳定且真实被消费方
调用的 GELU 作为 surrounding op；目标 `sdpa_math` 走 A1。

端到端入口 `script/e2e_flagos.py` 自建 4 层 Llama 风格 mini-LLM
（D128 · GQA 8/2 · vocab1024），每层直调本算子并把 `P` 送入注意力熵
正则，覆盖 forward、backward、8 步贪心生成与 FlagGems GELU。实测
推理 forward **1.07x**、仅 CE 训练 **1.45x**、CE+概率图熵正则训练
**1.48x**，多步生成 **1.09x**；fused backward off/on A/B **1.45-1.50x**。
原始数据见
[reports/e2e_flagos_p800-kunlunxin.json](reports/e2e_flagos_p800-kunlunxin.json)。

### 硬约束（本栈已内建）

1. Triton 启动必须包 `flag_gems.runtime.torch_device_fn.device` 上下文（#11）
2. N 尾块归约安全（pad / 两阶段）（#15a）
3. 不用 `@triton.autotune`（#15b 会选出非法 `num_warps`）
4. `register_a1` 返回的 lib **必须持有引用**（否则注册被 GC 掉）

</details>
