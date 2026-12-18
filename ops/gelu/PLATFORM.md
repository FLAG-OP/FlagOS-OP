# gelu · 平台绑定

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>FlagGems 5.3.5 CANN pow 修复实现复用（none/tanh 前反向; 双键注册） | [thead-ppu](reports/thead/thead-ppu/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约） | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现，Triton 显式可选 | — | — | — |
| dtype | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>A1 对原生实测样本 fp16、bf16、fp32；覆盖范围限原件列出的配置。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>性能记录覆盖 bfloat16, float16, float32<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>FP16、BF16、FP32。来源日志使用 p800-kunlunxin 别名，环境锁对应 p800-kunlunxin-gems5。 | — | — | — |
| shape / 布局 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>测试含 5000、5120、4097 等尾块维度和空输入，另有 4096、8192 方阵性能样本<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>覆盖范围限已归档三层样例和黄金数据；维度、布局及边界见 P800 报告。 | — | — | — |
| 注册与分发 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>aten::gelu 注册 AutogradCUDA，Op 拦截 9 次，inference_mode 命中 0 次<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>历史 C2 在 CUDA 基键注入 aten::gelu；EngineCore 中实际命中。安装包注册键和计数另需回收实机报告。 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>源码样例使用 AutogradCUDA，实际拦截见日志；安装候选的注册与命中另由 #88 真机验证。 | — | — | — |
| 前向 / 反向 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>FlagGems 5.3.5 none/tanh × fp16/bf16/fp32 回放前反向；bf16 none backward rel=0.0034… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>none 与 tanh 前向及解析反向，含负尾回放与可表示区梯度检查<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>适用梯度和输出最大差异见 framework 原始记录；证据仅覆盖记录中的样例。 | — | — | — |
| Kernel | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>最大误差 0.0009765625，确定性与输入敏感性检查通过<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'max_err': 0.001953125, 'sentinel': 'deterministic+sensitive', '… | — | — | — |
| Op | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>注册、拦截与反向检查通过<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'registered': 'aten::gelu@AutogradCUDA', 'intercepted_calls': 9,… | — | — | — |
| Framework | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 34 / engine总 36。生成窗… | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>小型 FFN 消费对照通过<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>真实 vLLM EngineCore 生成窗消费；tiny-Llama 0 次、tiny-GPT-2 34 次；零命中的模型仅提供路由边界。 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'consumer': 'mini FFN (Linear+GELU+Linear, bf16, 6-step autoreg)… | — | — | — |
| 黄金 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>triton: &#91;gelu:triton@cuda:6&#93; 150/150 PASS, worst=9.766e-04；native: &#91;gelu:nati…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>native 公共判据 143/144，BF16 tanh 反向保留 1 ULP 特例；Triton 144/144，ULP 对照 92/92。 | — | — | — |
| 精度 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>fp16 max_abs=0.000122070、rel=0.0000259551；bf16 max_abs=0.0000152588、rel=0.000… | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>triton: &#91;gelu:triton@cuda:6&#93; 150/150 PASS, worst=9.766e-04；native: &#91;gelu:nati…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>tiny-Llama 和 tiny-GPT-2 双跑各两条、每条16个生成 token 逐位一致；未提供局部浮点最大误差。 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>native 公共判据 143/144，BF16 tanh 反向保留 1 ULP 特例；Triton 144/144，ULP 对照 92/92。 | — | — | — |
| 性能 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/performance.md)<br>fp16 A1 0.1243 / native 0.0222 ms；bf16 A1 0.1388 / native 0.0218 ms；fp32 A1 0… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>tanh 下 FP16 的 8192×8192 为原生的 1.102 倍速度，4096×4096 为 0.458 倍<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/performance.md)<br>引擎生成观测 tiny-Llama baseline 0.2717s / injected 0.3377s，tiny-GPT-2 0.2717s / 0.… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/performance.md)<br>当前实现 72 项计时。native / Triton / FlagGems 几何均值 0.0341 / 0.0818 / 0.0851 ms；nativ… | — | — | — |
| 端到端 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 34 / engine总 36。生成窗… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>BF16 小型 FFN 基线与注入对照，logits 差为 0，Top-1 一致<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 0 / worker总 0 次，tiny-GPT-2 生成窗 34 /… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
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
| 注册 key | `AutogradCUDA`（thead 范式, 自带解析反向; inference_mode 零命中 = #19.3 边界） |
| Triton tanh | PPU triton 3.6.0 `tl.math` **无 tanh**（erf 有）→ 手写稳定 tanh `1-2/(exp(2\|x\|)+1)`（#13 同款, IEEE inf 算术溢出安全） |
| schema | `approximate` 为 **keyword-only**（位置传参在 C++ boxed redispatch 层同样报错） |
| 非有限值 | `gelu(+inf, none)`: 官方 CPU=NaN（golden 锚）vs 设备 erf 公式=+Inf——不定式两种合法 IEEE 解释, INFO case 不硬判（gen_golden 注） |
| FlagFix #5867 | 修复对象=ascend 后端 CANN pow 查表（geglu/gelu_and_mul/gelu.py）; **平台边界=昇腾**; PPU 不消费 CANN libdevice, 不可复现; 迁移的是写法规约（fp32 显式常量/无 int 指数）; 真武验收按本算子三层+黄金独立完成 |
| 性能 | `1.08–1.10×` 仅限 8192×8192 半精度（复跑 fp16=1.082×, 历史 JSON bf16=1.098×）; 小形状/4096×4096/fp32 走 native |

---

### 实测默认路由与回退（评审 2026-11-30 第 4 点落地）

- **路由**: 连续 + 半精度（fp16/bf16）+ numel ≥ 8192² → Triton;
  其余（小形状、fp32、4096² 及未测区间）→ 原生。依据
  reports/performance.md 实测: 8192² 半精度 1.088–1.102× 获胜,
  4096² 0.458–0.906×、小形状 ~0.147× 慢于 native。阈值取实测获胜
  边界（保守）; 中间区间补测后可调。
- **非连续**: `contiguous()` 后进 Triton（逐元素值不变, 输出与原生
  逐位一致）。原先"非连续走回退"已移除——基键（C2 注入）注册下
  回退的 CUDA redispatch 会重入自身（评审 CPU 等价注册复现）。
- **基键注入口径**: 路由关闭, 支持 dtype 全量 Triton（无双跑数值
  分化——C2 双跑 token 逐位一致）; 不支持的 dtype/形状显式报错防回环。
- **生产注册（AutogradCUDA）**: 回退 = CUDA redispatch → 原生
  （无重入——CUDA 键非本注册）。

### C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 本算子生产 impl 即自研 Triton kernel（无 aten::gelu redispatch）→
  基键 CUDA 注册**无回环**, 无需独立直调 impl（其余六个委托型算子的
  基键直调差异见各自 kernel.<op>_ppu_direct / PLATFORM.md）。
- C2 引擎双跑 token 逐位一致（tiny-GPT-2 前向 38 次命中, gelu MLP
  自然消费）; 生产注册仍 AutogradCUDA。


---

### Ascend 910（issue #72, 2026-12-08）

- 环境: Ascend910_9382 / CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 /
  FlagGems 5.3.5 / triton-ascend 3.5.1; C2 profile `ascend910-c2-vllm`
  （采集时物理 chip 2，其他卡被租户占用）。
- 实现: FlagGems 5.3.5 CANN pow 修复实现（none/tanh 前反向）（`kernel/ascend910.py`，公共分解在 `common/ascend_dense.py`）。
- 注册: 双键 **`AutogradPrivateUse1` + `PrivateUse1`**——grad/no_grad 走
  Autograd 键、inference_mode 走基键（`items.dispatch` 真机三口径表）。
- 边界: 非 NPU / 其他 dtype 显式报错; 归约族/gelu 组合路径比厂商 fused
  kernel 慢（见性能分册），精度达标。
- 证据: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)
  · `probes/out/ascend910_dense_p0_probe.json` · `probes/out/ascend910_dense_c2.json`
  · `reports/perf_gelu_ascend910.json`；C2：tiny GPT-2 生成命中 34；SmolLM2 用 SiLU 未消费。

</details>

<details>
<summary>P800 交付记录（PR #68）</summary>

### 2. 昆仑芯 P800（issue #64）

实测环境为 [`p800-kunlunxin-gems5`](evidence/kunlunxin-p800-2026-12-17/manifest.json)，
性能脚本使用 `--profile p800-kunlunxin` 选择后端。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（自带反向） |
| 默认路由 | **native 委托**。在 [2026-12-17 的 24 组前向对照](reports/performance.md#p800-results)中，native 均快于自研 Triton。设置 `GELU_P800_IMPL=triton` 可显式启用自研实现。 |
| 原生精度 | fp16 ≤2.7e-4 / bf16 ≤4.0e-3 / fp32 ≤1.2e-7; 边界样本（-0.0 符号、次正规输出清零、±1e30 bwd NaN）如实记录 |
| FlagFix 迁移 | 写法规约（x*x、fp32 常量、稳定 tanh）已入 `kernel/p800_kunlunxin.py`（GELU_P800_IMPL=triton 路径）; pow 问题的适用范围是 FlagGems 实现, 厂商 aten 二进制不受影响; FlagFix 负尾重放 4/4 PASS |
| 安装版 FlagGems 5.0.0 | 仅在 `2048×2048` 的 `none` 模式下，三种精度的延迟均低于 native。`tanh` 在 \|x\|≳12.93 时可产生 NaN。当前只作性能对照。 |
| 非连续/越界 | 非连续、非三 dtype、numel 超 int32 → 原生回退 |

</details>
