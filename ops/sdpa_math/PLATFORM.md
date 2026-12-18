# sdpa_math · 平台绑定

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

## 平台绑定清单（Platform Binding）— sdpa_math

> 当前交付包含三个平台：**ascend910**（自研 Triton：两段式 probs+PV，
> 小形状单 kernel 融合）、**p800-kunlunxin**（vendor O/LSE + exact-P
> + A1）与 **thead-ppu**（平头哥 ZW810E：flash/efficient 分流 + exact-P）。
> cpu 为 ATen 组合对照。
> 绑定结论移植时逐项重验；详细实验数据见 `reports/`。

### 1. 可直接复用（平台无关）

| 内容 | 位置 |
|---|---|
| fp32 语义参考 | `reference.py` |
| 黄金规格与数据 | `goldendata/`（CPU 生成） |
| 三层测试、性能脚本 | `test/`、`script/`（位置参数传平台） |
| A1 注册（含平台分发） | `register.py` |

### 2. ascend910 绑定（自研 Triton）

- A1 拦截 key **AutogradPrivateUse1**（sdpa 同结论）
- Triton tile 上限 64×64（单核 192KB UB——见 sdpa
  reports/perf_analysis.md，本算子同栈约束）
- 与 sdpa 全量版的关系：本算子是 `_scaled_dot_product_math` 的
  exact-P 分解路线；形状路由建议沿用 sdpa `kernel/auto_dispatch.py`
  的截流范式（大 S 走原生）
- **C2（vLLM-Ascend，profile `ascend910-c2-vllm`）**（issue #38，
  2026-10-31 复跑 @ `1dc1d8c`；2026-11-01 判定器修复后离线重判
  仍 `complete-pending-review` / exit 0，见
  [reports/c2_ascend910/acceptance_redecide.json](reports/c2_ascend910/acceptance_redecide.json)）:
  **c2-hit / complete-pending-review（待审阅，不写「C2 成立」）**——
  引擎侧 `FLAGOS_SDPA_MATH_ATTN=1` 补丁
  `NPUPlatform.get_attn_backend_cls` 返回 `FlagOSMathAttentionBackend` 后，
  EngineCore 真实前向命中 `aten::_scaled_dot_product_attention_math`
  2880 次（correctness 1440 + warmup 240 + measured 1200，阶段归因自洽）；
  同路径（baseline_math vs inject）C1 恒等 6/6 位级一致、prompt logprob
  max|Δ|=0.17 nats（<0.5 失效线）、性能门禁 inject/baseline_math 中位数比
  1.06 OK。与原生 `npu_fusion_attention` 的路径差（5/6 描述性对照）为
  数值精度差，如实单列、不豁免任何判据。
  **无补丁时默认路由仍为 `npu_fusion_attention`（forward_hits=0，
  known-issues #19）**。详见 [reports/c2_ascend910.md](reports/c2_ascend910.md)
  （含 attention 几何修复: query 累计端点切分 + 历史偏移 causal mask，
  CPU 回归 `tests/unit/test_flagos_math_attn_geometry.py`）。

### 3. p800-kunlunxin 绑定

- XMLIR 呈现 CUDA 张量（AutogradCUDA）
- vendor O/LSE 委托 + exact-P 补偿；`kernel/p800_fast_level.py`
- probes/ 归档（7 个探针）为该平台的证据链

### 3a. thead-ppu 绑定（平头哥 ZW810E，flash/efficient 分流 + exact-P）

环境锁定：开发容器 `flagos-ppu-wt-dev`（torch **2.10.0** CUDA 兼容层 /
triton **3.6.0**），16 卡均为 **PPU-ZW810E**，用卡 **6,7**（避 4/5/11）。
profile 显式 `--device thead-ppu`，测试设备默认 `cuda:6`，
`SDPA_MATH_TEST_DEVICE` 可覆盖。

#### 分叉判定（MERGE.md §0 → **结构级**）

sdpa_math 必须物化第二输出 P，不能整体替换为 flash/efficient——与 p800
同构为 vendor O/LSE + exact-P 补偿。故新增 `kernel/thead_fast_level.py`
（非参数级常数调整）。与 p800 的差异是**路由与 LSE 布局**（见下表），
写入本节防止后来者拿 p800 结论误用。

| 绑定项 | 结论 |
|---|---|
| 设备表现 | PPU 经 CUDA 兼容层直曝 `device.type="cuda"`；守卫以设备名含 `PPU` 为准（triton `PPUDriver` 为二路证据） |
| 注册 key | **`AutogradCUDA`**。`probes/thead_first_probe.py`：6/7 命中（零命中仅 `inference_mode`，known-issues #19）；与 p800/T1-sdpa/T2-embedding 一致选它 |
| 中央 YAML `dispatch_key` | **`CUDA`（基键，有意分层）**：中央 A1 消费点读它注入；`AutogradCUDA` inference_mode 零命中（#19.3）故不用。取证见 sdpa PLATFORM §3c-1 |
| 设备编号口径（PR36 条目 3） | yaml `torch_device: cuda:6` 与 `visible_devices "6,7"` 同取物理卡号，三层都落物理卡 6；换算与实测见 sdpa PLATFORM §3c-2 |
| 主实现（maskless 且非 causal 或 Sq==Skv） | flash 直调 `aten::_scaled_dot_product_flash_attention`。**LSE 精确 (B,H,Sq)，无 pad**。T1-sdpa 证原生 F.sdpa 内部即此 kernel |
| 主实现（带 mask 或非方阵 causal） | efficient 委托。**LSE 按 32 倍数 pad**——物化 P 前须 `lse[..., :Sq]` 切片（thead 专属，见下）；16B 不齐走 `_aligned_bias` |
| flash 非方阵 causal 缺陷 | PPU flash 对 Sq≠Skv 的 causal **不生效**（首测 flash O err≈2.0 vs efficient err≈0）——非方阵 causal 强制走 efficient |
| flash dtype 限制 | flash 仅 fp16/bf16（fp32 直调报 `FlashAttention only support fp16 and bf16 data type`） |
| fp32 路径 | 全量走 torch_level ATen 组合。mild 委托 err 3.6e-7 达标但 extreme scale=8 abs≈2e-5 超 1e-5 判卷线（T1-sdpa/p800 同判）；无 p800 bmm JIT 缺陷 |
| GQA | flash/efficient schema 均无 `enable_gqa` → `repeat_interleave` 扩 KV |
| bool_b1 头广播 mask | efficient 要求 bias 头维与 Hq 对齐——`(B,1,Sq,Skv)` 先 `expand` 到 Hq 再进 kernel |
| 全遮蔽行 | vendor LSE=0、out=0；naive exp(score−LSE) 出垃圾 P——mask/causal 零填充后 P=0（native 语义） |
| bf16 boundary | V≈dtype_max/2 时厂商 kernel O 中间量溢出（原生同溢出）；fp32 torch 路径保持有限。tail 判定: 有限子集 rel + inf parity |
| 性能 | `perf/baselines/thead-ppu.json`：0.328ms / 13.10 TFLOPS vs native math 0.782ms = **2.38x**；bench 六形状 0.97-1.06x；A1 包装 ~1.00x native |
| 跨层一致性缺证 | `run.py --consistency` 锚定 gelu_and_mul（A2）硬依赖 `flag_gems`——dev 容器无，结构性缺证（T1/T2 同根因）。op 层拦截 + 注册=直调逐位覆盖 |

表行拆出的补充细节：

- 注册 key 探针每 key 起独立进程；纯 `CUDA` 虽 7/7 全命中但反传带
  “未注册 Autograd kernel”警告，故选 `AutogradCUDA`。
- 中央 A1 消费点：`tests/framework_level/_harness.py` →
  `A1_DISPATCH_KEY` → `injection/sitecustomize.py`；另有
  `scripts/intake_validate.py`、`bench_dispatch.py`、
  `tests/op_level/test_a1.py` 同读。先例 `p800-kunlunxin{,-gems5}`=CUDA、
  `cambricon`=PrivateUse1 同型；复现 `python3 scripts/smoke_dispatch_key.py`。
- 设备编号：全仓仅三处写 `CUDA_VISIBLE_DEVICES`（`_harness.py:62`、
  `drift_study.py:31`、`b-fullstack/example.py:208`）且只写 vLLM 子进程
  env；被重映射的 `_vllm_runner.py` 只读 `engine_args()`/`name`、不读
  `torch_device`——无「重映射后 `cuda:6` 越界」路径。
  `SDPA_MATH_TEST_DEVICE` 覆盖值同样按物理卡号理解。
- LSE pad 实测：Sq=16→32、100→128、197→224；p800 XMLIR 栈无此 pad。
  efficient 的 bool mask 转 additive `-inf` bias；16B stride 不齐走
  `_aligned_bias` 列 pad（报错原文与 bf16 验收见 sdpa PLATFORM §3c-4）。

### 4. 新平台接入

参照 `ops/sdpa/MERGE.md` 七步流程（本算子暂无独立 MERGE.md，结构
对齐后可裁剪复用）；kernel 本体 + register 平台分发 + 三层验证 +
包化 `__init__.py`（已有）四件套不可省。

</details>
