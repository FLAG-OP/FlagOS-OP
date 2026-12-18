# sdpa_math · 多平台合入

<!-- operator-reports:begin -->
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

## 多平台合并流程（MERGE）— sdpa_math

> 新平台实现合入本目录的固定流程（裁剪自 ops/sdpa/MERGE.md 与
> ops/embedding/MERGE.md 范式）。核心原则：**黄金/测试/注册链复用，
> 只写 kernel 本体**。
> 当前已合并: ascend910（Triton）、p800-kunlunxin（vendor O/LSE）、
> thead-ppu（flash/efficient 分流 + exact-P）。

### 七步流程

1. **黄金复用**: `goldendata/` 平台无关（CPU 生成），新平台直接跑
   `script/check_accuracy.py`——不过黄金不谈合并
2. **kernel 本体**: `kernel/<platform>_level.py`（现有：
   `triton_level.py` ascend910 路线 / `p800_fast_level.py` vendor 路线 /
   `thead_fast_level.py` thead 分流路线）
3. **register 平台分发**: `register.py` 的 `_fwd`/backend 选择加平台
   分支（含 `_DEVICE_PROBE` 能力守卫参考 ops/embedding）
4. **_profile 探测链**: 平台 try-import 段（对齐 sdpa/embedding 顺序）
5. **三层验证**: `python3 test/{kernel,op,framework}_level.py <platform>`
   + `example.py <platform>` 一键
6. **包化回归**: `python3 ops/test_packaging.py`（全算子导入扫描）
7. **文档同步**: README/REPORT 平台列、reports/ 增量、PLATFORM.md
   绑定项、本文件、CHANGELOG

### 合并冲突解决范式（库级惯例）

- 文档冲突: 双方内容**并列**（验证矩阵按平台列拆行），不删任何一方
- 代码冲突: 统一采 platform facade / backend 选择器新范式
- rebase 后必须: 本机全链回归 + `ops/test_packaging.py` 双绿才可合并

### 绑定速查

见 [PLATFORM.md](PLATFORM.md)（ascend910 64×64 tile 上限 / p800
vendor O/LSE + exact-P / thead flash·efficient 分流 + LSE pad 切片）。

</details>
