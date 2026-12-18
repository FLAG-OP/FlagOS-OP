# native_layer_norm · 多平台合入

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>同式组合三元组（mean/rstd fp32）+ 原生反向（双键注册） | [thead-ppu](reports/thead/thead-ppu/README.md)<br>native 委托（native_layer_norm_backward 反向）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>native 委托（native_layer_norm_backward 反向） | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现 | — | — | — |
| dtype | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>A1 对原生实测样本 fp16、bf16、fp32；覆盖范围限原件列出的配置。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>实测覆盖fp32 / fp16 / bf16；本记录仅为thead-ppu开发栈<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>FP16、BF16、FP32。来源日志使用 p800-kunlunxin 别名，环境锁对应 p800-kunlunxin-gems5。 | — | — | — |
| shape / 布局 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>测试覆盖5000/5120/4097/1023/3072尾块尺寸及单行、空等边界用例；支持或报错语义按测试记录<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>覆盖范围限已归档三层样例和黄金数据；维度、布局及边界见 P800 报告。 | — | — | — |
| 注册与分发 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>AutogradCUDA；op层命中4次，inference_mode命中0，本C1记录不借用C2基键路径<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>历史 C2 在 CUDA 基键注入 aten::native_layer_norm.out；由 layer_norm 直调显式 .out 成对计数。安装包… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>源码样例使用 AutogradCUDA，实际拦截见日志；安装候选的注册与命中另由 #88 真机验证。 | — | — | — |
| 前向 / 反向 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>三返回值前向及native_layer_norm_backward反向通过；冻结非单位weight、仅input需梯度时，对照CPU的input grad…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/development.md)<br>适用梯度和输出最大差异见 framework 原始记录；证据仅覆盖记录中的样例。 | — | — | — |
| Kernel | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>三 dtype 直调及哨兵通过，max_err=0.001953125<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'max_err': 0.0004882812, 'sentinel': 'deterministic+sensitive',… | — | — | — |
| Op | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>注册/精度/反向与回退验证通过；op层拦截4次，inference_mode命中0<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'registered': 'aten::native_layer_norm@AutogradCUDA', 'intercept… | — | — | — |
| Framework | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 0 / engine总 0。生成 hi… | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>bf16 pre-LN block（LN+Linear+GELU+Linear）基线/注入 logits_diff=0，greedy_match=True<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>真实 vLLM EngineCore 生成窗消费；tiny-Llama 0 次、tiny-GPT-2 85 次；零命中的模型仅提供路由边界。 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'consumer': 'pre-LN block (LN+Linear+GELU+Linear, bf16)', 'logit… | — | — | — |
| 黄金 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>24/24 PASS，报告 worst=4.883e-4<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>&#91;native_layer_norm:native@cuda:1&#93; 24 / 24 PASS, worst=4.883e-04 | — | — | — |
| 精度 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>fp16 max_abs=0.000976563、rel=0.000196078；bf16 max_abs=0.0156250、rel=0.0031250… | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>24/24 PASS，报告 worst=4.883e-4；黄金实测记录，容差规则见精度分册，未将阈值作为误差<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>tiny-Llama 和 tiny-GPT-2 双跑各两条、每条16个生成 token 逐位一致；未提供局部浮点最大误差。 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>&#91;native_layer_norm:native@cuda:1&#93; 24 / 24 PASS, worst=4.883e-04 | — | — | — |
| 性能 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/performance.md)<br>fp16 A1 0.1718 / native 0.0243 ms；bf16 A1 0.1699 / native 0.0262 ms；fp32 A1 0… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>fp16 tokens=hidden=4096，native_impl 0.039ms、native_direct 0.0388ms；warmup20/i…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/performance.md)<br>引擎生成观测 tiny-Llama baseline 0.2717s / injected 0.3377s，tiny-GPT-2 0.2717s / 0.… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/performance.md)<br>性能数据为已归档调用延迟，不外推全部形状；详见 P800 逐条记录。 | — | — | — |
| 端到端 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 0 / engine总 0。生成 hi… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 pre-LN block（LN+Linear+GELU+Linear）基线/注入 logits_diff=0，greedy_ma…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 0 / worker总 0 次，tiny-GPT-2 生成窗 85 /… | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
| 证据等级 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>C2-routing-boundary | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](reports/thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>PASS | — | — | — |
| 随包发布 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin-gems5](reports/kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 多平台合并流程（MERGE）— native_layer_norm

> 新平台实现合入本目录的固定流程。范式实证: thead-ppu（issue #55 首平台）
> → ascend910（issue #72, 2026-12-08）; 昆仑芯 P800 在途 PR #68。
> 核心原则: **黄金/测试/注册链复用, 只写 kernel 本体**
> （`kernel/platform.py` 中性 facade 路由）。

### 七步流程（ascend910 实际执行记录）

1. **黄金复用**: `goldendata/` 平台无关（CPU 生成），新平台直接跑
   `script/check_accuracy.py --impl native --device npu:0`——不过黄金不谈
   合并（Ascend 24/146/150 例按算子全过，见 reports/accuracy.md）
2. **kernel 本体**: `kernel/ascend910.py`——`PLATFORM` / `SUPPORTED_DTYPES`
   / 中性函数 / `_DEVICE_PROBE` 四件套（原生委托（三元组）+ 原生反向；实现在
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
   reports/perf_native_layer_norm_ascend910.json`；真实引擎 C2 见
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

<details>
<summary>P800 交付记录（PR #68）</summary>

### 七步流程（p800-kunlunxin 实际执行记录）

1. **黄金复用**: `goldendata/` 平台无关（CPU 生成）, 新平台跑
   `script/check_accuracy.py --profile p800-kunlunxin`——不过黄金不谈合并
2. **kernel 本体**: `kernel/p800_kunlunxin.py`（native 委托, 后端键 CUDA
   redispatch; 前置取证见 probes/p800_dense_sparse_report.md）
3. **facade**: `kernel/platform.py`——`PLATFORM_MODULES` 映射 + 中性 API
   （thead_ppu 加中性别名, 行为不变）
4. **register 选择器**: `_BACKENDS` 加一行 + AutogradCUDA/CUDA 双候选按
   **栈身份**路由（torch_xmlir 可导入 → p800; 设备名含 PPU → thead;
   进程级缓存）
5. **_profile 探测链**: `_profile.py` 加 p800 分支（默认 `cuda:1`, 环境变量
   可覆盖; 自动探测链 mlu → xmlir → PPU → npu → cpu）
6. **三层验证**: `python3 example.py p800-kunlunxin` 一键 +
   `script/check_accuracy.py --impl native --profile p800-kunlunxin`
7. **文档同步**: README / REPORT 平台列、reports/ 增量、本文件与
   PLATFORM.md p800 节、catalog.yaml、env lock

### 验证矩阵终态（三平台）

| 层 | 命令 | 结果 |
|---|---|---|
| 三层（thead-ppu） | `python3 example.py thead-ppu` | PR for #55 已交付（ppu 侧记录） |
| 三层（p800-kunlunxin） | `python3 example.py p800-kunlunxin` | ✅ 三层全绿（2026-11-30, 物理 XPU2） |
| 黄金（p800） | `script/check_accuracy.py --impl native --profile p800-kunlunxin` | ✅ 见 reports/accuracy.md |
| 包化共存 | `python3 ops/test_packaging.py` | 见 reports/test-report.md（容器 torch_npu 缺项为在册环境限制） |
| kernel（thead-ppu） | `python3 test/kernel_level.py thead-ppu` | issue #55 已交付 |
| kernel（ascend910） | `python3 test/kernel_level.py ascend910` | ✅（见 reports/test-report.md） |
| op（ascend910） | `python3 test/op_level.py ascend910` | ✅ 双键拦截; inference_mode 命中 1 |
| framework（ascend910） | `python3 test/framework_level.py ascend910` | ✅ mini consumer 容差对拍 |
| 黄金（ascend910） | `script/check_accuracy.py --device npu:0` | ✅（见 reports/accuracy.md） |

### 合并冲突解决范式

- 文档冲突: 双方内容**并列**（PLATFORM.md 按平台分节）, 不删任何一方
- 代码冲突: 统一采 **platform facade** 新范式（`kernel/platform.py` 中性
  API; 旧裸 `from kernel.thead_ppu import` 全部迁移）
- rebase 后必须: 本机全链回归 + `ops/test_packaging.py`（多算子同进程）
  + `scripts/build_ops_index.py --check` 双绿才可合并

</details>
