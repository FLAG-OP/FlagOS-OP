# gelu · 开发

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>FlagGems 5.3.5 CANN pow 修复实现复用（none/tanh 前反向; 双键注册） | [thead-ppu](thead/thead-ppu/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现，Triton 显式可选 | — | — | — |
| dtype | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/development.md)<br>A1 对原生实测样本 fp16、bf16、fp32；覆盖范围限原件列出的配置。 | [thead-ppu](thead/thead-ppu/development.md)<br>性能记录覆盖 bfloat16, float16, float32<br><br>[thead-ppu-c2](thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/development.md)<br>FP16、BF16、FP32。来源日志使用 p800-kunlunxin 别名，环境锁对应 p800-kunlunxin-gems5。 | — | — | — |
| shape / 布局 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/development.md)<br>测试含 5000、5120、4097 等尾块维度和空输入，另有 4096、8192 方阵性能样本<br><br>[thead-ppu-c2](thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/development.md)<br>覆盖范围限已归档三层样例和黄金数据；维度、布局及边界见 P800 报告。 | — | — | — |
| 注册与分发 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/development.md)<br>AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode… | [thead-ppu](thead/thead-ppu/development.md)<br>aten::gelu 注册 AutogradCUDA，Op 拦截 9 次，inference_mode 命中 0 次<br><br>[thead-ppu-c2](thead/thead-ppu-c2/development.md)<br>历史 C2 在 CUDA 基键注入 aten::gelu；EngineCore 中实际命中。安装包注册键和计数另需回收实机报告。 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/development.md)<br>源码样例使用 AutogradCUDA，实际拦截见日志；安装候选的注册与命中另由 #88 真机验证。 | — | — | — |
| 前向 / 反向 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/development.md)<br>FlagGems 5.3.5 none/tanh × fp16/bf16/fp32 回放前反向；bf16 none backward rel=0.0034… | [thead-ppu](thead/thead-ppu/development.md)<br>none 与 tanh 前向及解析反向，含负尾回放与可表示区梯度检查<br><br>[thead-ppu-c2](thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/development.md)<br>适用梯度和输出最大差异见 framework 原始记录；证据仅覆盖记录中的样例。 | — | — | — |
| 端到端 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 34 / engine总 36。生成窗… | [thead-ppu](thead/thead-ppu/e2e.md)<br>BF16 小型 FFN 基线与注入对照，logits 差为 0，Top-1 一致<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 0 / worker总 0 次，tiny-GPT-2 生成窗 34 /… | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
| 证据等级 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>PASS | — | — | — |
| 随包发布 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 开发报告: gelu（issue #55, 2026-11-25/26）

### 1. 语义定义
GELU（none/tanh 双模式）+ 解析 backward；FlagFix #5867 迁移记录。参考实现 `reference.py`（fp32 内部精度 + cast 回,
docs/acceptance.md 参考实现约定）; 判卷口径见 accuracy.md。

### 2. 实现选型
Triton 自研（#11 device 上下文 / #15 不适用[无归约] / geluFIX 写法规约）。选型依据（真机探针 probes/thead_dense_p0_probe.py, 卡6）:
- 原生可用性与精度取证 → 复用/自研裁定;
- redispatch 键口径: **后端键 CUDA** 与直调逐位一致;
  CompositeExplicitAutograd 落 ATen 组合分解, 半精度分化（bf16 LN 差 0.031 实证）;
- 注册键口径: **AutogradCUDA**（CUDA 基键注册会覆盖该栈 autocast 粘合并
  致同键 redispatch 重入——RecursionError 实证）。

### 3. dispatch 证据链
注册 `aten::gelu@AutogradCUDA`; op 层拦截/回退/反向三段验证全绿
（intercepted_calls 见 test-report.md）。

### 4. 测试设计
三层覆盖要点: 非 BLOCK 整倍数维度（3072/5000/5120/4097/1023, #15a 教训）、
三 dtype、哨兵（确定性 + 输入敏感）、边界输入、反向对拍（vs fp32/CPU 参考）。

### 5. 黄金与精度
CPU 权威黄金（seed 可复现 + sha256 索引）; 官方 CPU ATen 语义对拍内建于
gen_golden; 真机校验结果见 accuracy.md。

### 6. 性能
短采样 + synchronize 口径; native/direct/reference 三方对照,
数字见 performance.md（可由 script/bench_perf.py 复现）。

### 7. 交付物
README / REPORT / PLATFORM / reports 四件套 / goldendata（spec+README,
data 不入库）/ script 三件套 / test 三层 / example 一键 / probes 取证。

</details>
