# gelu · 多平台合入

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>FlagGems 5.3.5 CANN pow 修复实现复用（none/tanh 前反向; 双键注册） | [thead-ppu](reports/thead/thead-ppu/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约） | — | — | — | — |
| dtype | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>A1 对原生实测样本 fp16、bf16、fp32；覆盖范围限原件列出的配置。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>性能记录覆盖 bfloat16, float16, float32<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | — | — | — | — |
| shape / 布局 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>测试含 5000、5120、4097 等尾块维度和空输入，另有 4096、8192 方阵性能样本<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | — | — | — | — |
| 注册与分发 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>aten::gelu 注册 AutogradCUDA，Op 拦截 9 次，inference_mode 命中 0 次<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>历史 C2 在 CUDA 基键注入 aten::gelu；EngineCore 中实际命中。安装包注册键和计数另需回收实机报告。 | — | — | — | — |
| 前向 / 反向 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>FlagGems 5.3.5 none/tanh × fp16/bf16/fp32 回放前反向；bf16 none backward rel=0.0034… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>none 与 tanh 前向及解析反向，含负尾回放与可表示区梯度检查<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | — | — | — | — |
| Kernel | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>最大误差 0.0009765625，确定性与输入敏感性检查通过<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | — | — | — | — |
| Op | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>注册、拦截与反向检查通过<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | — | — | — | — |
| Framework | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 34 / engine总 36。生成窗… | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>小型 FFN 消费对照通过<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>真实 vLLM EngineCore 生成窗消费；tiny-Llama 0 次、tiny-GPT-2 34 次；零命中的模型仅提供路由边界。 | — | — | — | — |
| 黄金 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>triton: &#91;gelu:triton@cuda:6&#93; 150/150 PASS, worst=9.766e-04；native: &#91;gelu:nati…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | — | — | — | — |
| 精度 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>fp16 max_abs=0.000122070、rel=0.0000259551；bf16 max_abs=0.0000152588、rel=0.000… | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>triton: &#91;gelu:triton@cuda:6&#93; 150/150 PASS, worst=9.766e-04；native: &#91;gelu:nati…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>tiny-Llama 和 tiny-GPT-2 双跑各两条、每条16个生成 token 逐位一致；未提供局部浮点最大误差。 | — | — | — | — |
| 性能 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/performance.md)<br>fp16 A1 0.1243 / native 0.0222 ms；bf16 A1 0.1388 / native 0.0218 ms；fp32 A1 0… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>tanh 下 FP16 的 8192×8192 为原生的 1.102 倍速度，4096×4096 为 0.458 倍<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/performance.md)<br>引擎生成观测 tiny-Llama baseline 0.2717s / injected 0.3377s，tiny-GPT-2 0.2717s / 0.… | — | — | — | — |
| 端到端 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 34 / engine总 36。生成窗… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>BF16 小型 FFN 基线与注入对照，logits 差为 0，Top-1 一致<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 0 / worker总 0 次，tiny-GPT-2 生成窗 34 /… | — | — | — | — |
| 证据等级 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>C2 | — | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](reports/thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>PASS | — | — | — | — |
| 随包发布 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | — | — | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 多平台合并流程（MERGE）— gelu

> 新平台实现合入本目录的固定流程。范式实证: thead-ppu（issue #55 首平台）
> → ascend910（issue #72, 2026-12-08）; 昆仑芯 P800 在途 PR #68。
> 核心原则: **黄金/测试/注册链复用, 只写 kernel 本体**
> （`kernel/platform.py` 中性 facade 路由）。

### 七步流程（ascend910 实际执行记录）

1. **黄金复用**: `goldendata/` 平台无关（CPU 生成），新平台直接跑
   `script/check_accuracy.py --impl native --device npu:0`——不过黄金不谈
   合并（Ascend 24/146/150 例按算子全过，见 reports/accuracy.md）
2. **kernel 本体**: `kernel/ascend910.py`——`PLATFORM` / `SUPPORTED_DTYPES`
   / 中性函数 / `_DEVICE_PROBE` 四件套（Triton 自研（thead）/ FlagGems CANN 修复复用（ascend）；实现在
   `common/ascend_dense.py` 复用，绑定守卫在算子目录）
3. **facade**: `kernel/platform.py`——`PLATFORM_MODULES` 加
   `"ascend910": "ascend910"` + `backend_fn` 中性名解析
   （thead 保留 `*_ppu` 历史命名）
4. **register 选择器**: `register.py` 的 `_BACKENDS` 加 ascend910;
   `_backend_for` 识别 `AutogradPrivateUse1` / `PrivateUse1` →
   ascend; Ascend 注册 **双键**（AutogradPrivateUse1 + PrivateUse1; grad/no_grad 走 Autograd 键,
   inference_mode 走基键）；thead 保持 AutogradCUDA
5. **_profile 探测链**: `_profile.py` 加 ascend910 分支（默认 `npu:0`，
   `<OP>_TEST_DEVICE` 可覆盖; 自动探测链 mlu → xmlir → PPU → npu → cpu）
6. **三层验证**: `python3 test/kernel_level.py ascend910` /
   `test/op_level.py` / `test/framework_level.py` 全绿；
   `script/check_accuracy.py --device npu:0` 过黄金；
   `script/bench_perf.py --device npu:0 --json-out
   reports/perf_gelu_ascend910.json`；真实引擎 C2 见
   `probes/ascend910_dense_c2.py`
7. **文档同步**: README / REPORT 平台列、reports/ 增量、本文件与
   PLATFORM.md 平台分节、catalog.yaml（逐 profile 证据记录）、
   env lock、CHANGELOG

### 合并冲突解决范式

- 文档冲突: 双方内容**并列**（PLATFORM.md 按平台分节）, 不删任何一方
- 代码冲突: 统一采 **platform facade** 新范式（`kernel/platform.py` 中性
  API; 旧裸 `from kernel.thead_ppu import` 全部迁移）
- rebase 后必须: 本机全链回归 + `ops/test_packaging.py`（多算子同进程）
  + `scripts/build_ops_index.py --check` 双绿才可合并

### 验证矩阵终态（当前已交付平台）

| 层 | 命令 | 结果 |
|---|---|---|
| kernel（thead-ppu） | `python3 test/kernel_level.py thead-ppu` | issue #55 已交付 |
| kernel（ascend910） | `python3 test/kernel_level.py ascend910` | ✅（见 reports/test-report.md） |
| op（ascend910） | `python3 test/op_level.py ascend910` | ✅ 双键拦截; inference_mode 命中 1 |
| framework（ascend910） | `python3 test/framework_level.py ascend910` | ✅ mini consumer 容差对拍 |
| 黄金（ascend910） | `script/check_accuracy.py --device npu:0` | ✅（见 reports/accuracy.md） |
| 包化共存 | `python3 ops/test_packaging.py` | 全算子导入扫描（按环境） |

</details>
