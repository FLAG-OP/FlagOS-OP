# softmax · 平台绑定

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>fp32 域 max/exp/sum 组合 + dtype/h2f 语义（双键注册） | [thead-ppu](reports/thead/thead-ppu/README.md)<br>native 委托（softmax.int 重载 + 解析反向）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>native 委托（softmax.int 重载 + 解析反向） | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现 | — | — | — |
| dtype | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>A1 对原生实测样本 fp16、bf16、fp32；覆盖范围限原件列出的配置。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>实测覆盖fp32 / fp16 / bf16；本记录仅为thead-ppu开发栈<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>FP16、BF16、FP32。来源日志使用 p800-kunlunxin 别名，环境锁对应 p800-kunlunxin-gems5。 | — | — | — |
| shape / 布局 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>测试覆盖5000/5120/4097/1023/3072尾块尺寸及单行、空等边界用例；支持或报错语义按测试记录<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>覆盖范围限已归档三层样例和黄金数据；维度、布局及边界见 P800 报告。 | — | — | — |
| 注册与分发 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>AutogradCUDA；op层命中12次，inference_mode命中0，本C1记录不借用C2基键路径<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>历史 A1 使用 CUDA 设备键直调，注册成功与生成阶段命中分别核对 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>源码样例使用 AutogradCUDA，实际拦截见日志；安装候选的注册与命中另由 #88 真机验证。 | — | — | — |
| 前向 / 反向 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>原生委托前向、解析反向及op层反向验证通过；开发分册未单列反向最大误差<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>适用梯度和输出最大差异见 framework 原始记录；证据仅覆盖记录中的样例。 | — | — | — |
| Kernel | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>三 dtype 直调及哨兵通过，max_err=0<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'max_err': 0.0, 'sentinel': 'deterministic+sensitive', 'latency_… | — | — | — |
| Op | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>注册/精度/反向与回退验证通过；op层拦截12次，inference_mode命中0<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'registered': 'aten::softmax@AutogradCUDA', 'intercepted_calls':… | — | — | — |
| Framework | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 3，GPT-2 生成 0 / engine总 3。生成 hi… | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>bf16 mini-attention softmax(scores) 基线/注入 out_diff=0，continuation_match=True<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>两模型各有 4 次预热调用，生成阶段均为零命中 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'consumer': 'mini-attention softmax(scores) (bf16)', 'out_diff':… | — | — | — |
| 黄金 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>24/24 PASS，报告 worst=3.576e-7<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>&#91;softmax:native@cuda:1&#93; 24 / 24 PASS, worst=4.768e-07 | — | — | — |
| 精度 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>fp16 max_abs=0.0000152588、rel=0.000255754；bf16 max_abs=0.00000762939、rel=0.00… | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>24/24 PASS，报告 worst=3.576e-7；黄金实测记录，容差规则见精度分册，未将阈值作为误差<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>tiny-Llama 与 tiny-GPT-2 的基线、注入 token 序列分别一致，不能据此推断该算子的局部误差 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>&#91;softmax:native@cuda:1&#93; 24 / 24 PASS, worst=4.768e-07 | — | — | — |
| 性能 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/performance.md)<br>fp16 A1 0.1065 / native 0.0203 ms；bf16 A1 0.1021 / native 0.0194 ms；fp32 A1 0… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>fp16 shape=&#91;8,32,2048,2048&#93;，native_impl 4.1583ms、native_direct 4.1583ms；warmu…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/performance.md)<br>模型级基线 / 注入用时（秒）为 tiny-llama 0.2717 / 0.3377，tiny-gpt2 0.2717 / 0.4448，生成阶段未消费… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/performance.md)<br>性能数据为已归档调用延迟，不外推全部形状；详见 P800 逐条记录。 | — | — | — |
| 端到端 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 3，GPT-2 生成 0 / engine总 3。生成 hi… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 mini-attention softmax(scores) 基线/注入 out_diff=0，continuation_mat…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>2026-12-01 复测仅确认路由边界。两模型各有 4 次预热调用，生成阶段均为零命中 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
| 证据等级 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>C2-routing-boundary | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>C2-routing-boundary | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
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
| 注册 key | `AutogradCUDA`（thead 范式, 解析反向） |
| 重载集 | 本栈 `int/Dimname/int_out`（**无 int_dtype**）; `Library.impl` 必须按 **`softmax.int`** 重载名绑定——裸名绑定注册到无 schema 空壳, 调用永不命中（op 层实证） |
| dtype 语义 | h2f 仅 Half（厂商限制, 实证）; bf16→fp32 走同 dtype 计算 + cast |
| 反向 | dX = Y⊙(g − (Y⊙g).sum(dim))（输出保存复用, 免重算） |

---

### C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身 → 基键口径使用 `softmax_ppu_direct`:
  按 ATen SoftMax.cpp 组合复刻——fp16 输入 + dtype=fp32（CUDA 兼容栈）
  走 h2f; 其余 dtype 情形**先转再算**（真机实证「先算再转」与原生分化
  max|diff|≈1.3e-4, 不可用）; 计算显式走 ``_softmax.out``——同进程注册
  ops._softmax 时落入其 ``.out`` 基键直调 → **双 ATen 入口同链路消费,
  命中分别计数**。
- **逐位一致实证**: 本栈真机 softmax ≡ _softmax（成对委托, 逐位）;
  C2 引擎双跑 token 逐位一致（采样路径 softmax 4 次/模型）。
- **边界**: 生产注册仍 AutogradCUDA。


---

### Ascend 910（issue #72, 2026-12-08）

- 环境: Ascend910_9382 / CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 /
  FlagGems 5.3.5 / triton-ascend 3.5.1; C2 profile `ascend910-c2-vllm`
  （采集时物理 chip 2，其他卡被租户占用）。
- 实现: fp32 域 max/exp/sum 组合（dtype/h2f 语义；显式 dtype 先 cast 再归约；
  **有限标量恒 1**，NaN/±Inf 标量按浮点传播为 NaN（与原生一致）；空维先校验
  dim；显式输出 dtype 限 fp16/bf16/fp32，int64/bool 转换前显式拒绝）
  （`kernel/ascend910.py`，公共分解在 `common/ascend_dense.py`）。
  **Ascend 公开实现不调用 `aten::_softmax`**，单独注册 ops/_softmax 时
  公开入口不消费其 Python 注册面（双入口独立计数）。
- 注册: 双键 **`AutogradPrivateUse1` + `PrivateUse1`**——grad/no_grad 走
  Autograd 键、inference_mode 走基键（`items.dispatch` 真机三口径表）。
- 边界: 非 NPU / 其他 dtype 显式报错; 归约族/gelu 组合路径比厂商 fused
  kernel 慢（见性能分册），精度达标。
- 证据: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)
  · `probes/out/ascend910_dense_p0_probe.json` · `probes/out/ascend910_dense_c2.json`
  · `reports/perf_softmax_ascend910.json`；C2-routing-boundary：warmup 命中 3、生成 0；引擎内定向探针 rel ~1e-5。

</details>

<details>
<summary>P800 交付记录（PR #68）</summary>

### 2. p800-kunlunxin（issue #64, 本轮）

> 同上环境; 取证 §2.1/§2.4。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`，按 **`softmax.int` 重载名绑定**（本栈重载集 int/Dimname/int_out, 无 int_dtype; 按裸名注册到空壳永不命中——thead 侧同结论） |
| redispatch 键 | 后端键 CUDA 的 ``softmax.int`` 组合（dtype 转换由组合处理, 真机 rel 2.5e-7） |
| 原生精度 | fp16 2.4e-4 / bf16 2.0e-3 / fp32 3.6e-7（含反向; 尾块 3072/5000/5120; NaN/-inf/大 logits 边界） |
| 安装版 FlagGems | `_softmax` kernel (32,3072) fp16 **kernel exception（719）**→ 不路由 |

</details>
