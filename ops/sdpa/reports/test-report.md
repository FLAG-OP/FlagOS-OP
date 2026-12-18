# sdpa · 测试

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>Triton | [thead-ppu](thead/thead-ppu/README.md)<br>flash/efficient 分流委托 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>厂商 efficient attention 委托 | [mlu590](cambricon/mlu590/README.md)<br>TMO / fused overrideable 委托 | — | — |
| Kernel | [ascend910](ascend/ascend910/test-report.md)<br>历史 Ascend kernel 36组；后续其他平台37组不在此处合并 | [thead-ppu](thead/thead-ppu/test-report.md)<br>37/37；fp32 ≤3.6e-6 / fp16 ≤9.8e-4 / bf16 3.91e-3；哨兵通过；1k D128 ~0.12ms | [p800-kunlunxin](kunlunxin/p800-kunlunxin/test-report.md)<br>37/37；普通 fp32 ≤5e-7，bf16 最大 3.906e-3；哨兵通过 | [mlu590](cambricon/mlu590/test-report.md)<br>37/37；fp32 1.79e-7 / fp16 4.88e-4 / bf16 3.91e-3；哨兵通过；1k D128 0.25ms | — | — |
| Op | [ascend910](ascend/ascend910/test-report.md)<br>注册后计数大于 0，与直调逐位一致，原生对照输出差 1.2e-4 | [thead-ppu](thead/thead-ppu/test-report.md)<br>✅ AutogradCUDA 拦截 3 次、注册=直调逐位、vs 原生 0.0、梯度过；非方阵 causal 梯度 1.22e-4/1.26e-4/1.9… | [p800-kunlunxin](kunlunxin/p800-kunlunxin/test-report.md)<br>✅ AutogradCUDA 拦截、注册=直调、direct 与 A1 梯度通过 | [mlu590](cambricon/mlu590/test-report.md)<br>✅ AutogradPrivateUse1 拦截、注册=直调(逐位)、vs 原生 4.88e-4、梯度通过 | — | — |
| Framework | [ascend910](ascend/ascend910/test-report.md)<br>历史 mini-decoder 双跑拦截 28 次，logits 差 1.95e-3，续写一致率 1.00 | [thead-ppu](thead/thead-ppu/test-report.md)<br>mini-decoder harness 拦截 28；logits diff=0.0；top1/贪心续写一致率 1.00（非真实 vLLM） | [p800-kunlunxin](kunlunxin/p800-kunlunxin/test-report.md)<br>mini-decoder harness 拦截 28；logits diff=0；贪心续写一致率 1.00（非真实 vLLM） | [mlu590](cambricon/mlu590/test-report.md)<br>mini-decoder harness 拦截 28；logits 1.95e-3；贪心续写一致率 1.00（非真实 vLLM） | — | — |
| 端到端 | [ascend910](ascend/ascend910/e2e.md)<br>轻量 mini-decoder 对照续写一致率 1.00，验证范围为最小消费者，未验证真实 vLLM | [thead-ppu](thead/thead-ppu/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits diff=0.0；top1/贪心续写一致率 1.00（非真实 vLLM） | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits diff=0；贪心续写一致率 1.00（非真实 vLLM） | [mlu590](cambricon/mlu590/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits 1.95e-3；贪心续写一致率 1.00（非真实 vLLM） | — | — |
| 证据等级 | [ascend910](ascend/ascend910/e2e.md)<br>C1 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [mlu590](cambricon/mlu590/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | [ascend910](ascend/ascend910/README.md)<br>未声明 | [thead-ppu](thead/thead-ppu/README.md)<br>未声明 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [mlu590](cambricon/mlu590/README.md)<br>未声明 | — | — |
| 随包发布 | [ascend910](ascend/ascend910/README.md)<br>候选实测，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>候选实测环境 thead-ppu-c2，尚未批准 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [mlu590](cambricon/mlu590/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 算子测试报告: sdpa

| 项 | 值 |
|---|---|
| 算子名称 | `aten::scaled_dot_product_attention` |
| 实现路线 / 开发级别 | A1 torch 算子替换 / Triton（Ascend）+ 厂商委托（P800 · MLU590） |
| 目标设备 | `ascend910` · `p800-kunlunxin` · `mlu590` |
| 测试日期 | 2026-09-16（Ascend）· 2026-09-22/24（P800）· 2026-09-23（MLU590） |
| 结论 | **三平台通过**（MLU590 见 §7 与 [reports/mlu590.md](mlu590.md)；示例填充见 [sdpa_mlu590_test_report](../../../reports/examples/sdpa_mlu590_test_report.md)） |

### 1. 测试范围

| 层级 | 是否覆盖 | 入口 | 结果 |
|---|---|---|---|
| kernel 层（精度/哨兵/性能） | ✅ | `test/kernel_level.py` | PASS（37 组 + 哨兵 + 快速性能；Ascend 36 组历史保留） |
| 框架层（注册/拦截/梯度） | ✅ | `test/op_level.py` | PASS（拦截命中 · 逐位一致 · 梯度 vs 原生） |
| 应用层（消费方双跑） | ✅ | `test/framework_level.py` | PASS（轻量 mini-decoder harness: 拦截 28 · logits 1.95e-3 · 续写一致率 1.00；非真实 vLLM） |
| 黄金回归 | ✅ | `script/gen_golden.py` + `check_accuracy.py` | Ascend 历史 265/265；P800 397/397（§6） |
| 性能三方对照 | ✅ | `script/bench_perf.py` | OK（fp16/bf16 各 6 形状） |
| 平台守卫（三层） | ✅ | `probes/guard_check.py` | PASS（元数据/调用拦截/注册正向） |
| 写法变体回归 | ✅ | `script/perf_variants.py` | PASS（8 变体数值全过；V4 已合入） |
| 一键复跑 | ✅ | `python3 example.py` | 三层全绿 |

### 2. 环境

Ascend 910_9382 (CANN 9.0.0) · torch 2.10.0+cpu · torch_npu 2.10.0 ·
triton 3.5.1 · flag_gems 5.3.5 · python 3.11.15（详见开发报告§1）。

### 3. 精度结果

容差: fp32=1e-5 abs · fp16/bf16=2e-2 abs · extreme 相对 5e-3。

#### kernel 层直测（36 组 = 12 shape × 3 dtype）

| dtype | max err | 容差 | 判定 |
|---|---|---|---|
| fp32 | 1.2e-7 | 1e-5 | ✓（ieee dot） |
| fp16 | 9.8e-4 | 2e-2 | ✓ |
| bf16 | 3.9e-3 | 2e-2 | ✓ |

shape 覆盖: 基础/批量/尾块 100·333/ViT D=80/GQA/bool mask/float
mask/Sq=1 decode。哨兵: 确定性 ✓（两次调用位级一致）· 输入敏感 ✓。

#### 黄金回归（265 组）

| 实现 | PASS | worst |
|---|---|---|
| 自研 Triton | 265/265 | 7.8e-3（bf16 bool-mask 组） |
| 原生 NPU（对照 shim） | 265/265 | 3.9e-3 |
| reference @ CPU | 265/265 | 0 |

#### 框架层（A1 注册后）

拦截命中（count>0）；注册路径输出与直调**逐位一致**；vs 未注册
原生输出 1.2e-4（两实现数学等价的数值差）。梯度 vs 原生独立进程:
dq 4.9e-4 · dk 4.9e-4 · dv 3.9e-3。

### 4. 性能结果

@ S=2048 D=128 H=16 causal（详见[性能分册](performance.md)）:

| 实现 | 延迟 | 相对自研 |
|---|---|---|
| 自研 Triton | 1.44 ms | 1.00x |
| 原生 CANN | 0.22 ms | 6.5x 快 |
| FlagGems 5.3.5 直调 | 25.0 ms | 17.4x 慢 |

### 5. 问题与风险

| # | 描述 | 影响 | 状态 |
|---|---|---|---|
| 1 | 应用层为轻量消费方（非真实 vLLM） | 真实引擎行为待环境具备后补验 | 已按 softmax-fullstack 先例落地双跑 |
| 2 | 注册进程内不可撤销 | 混跑需子进程 | 已在测试中隔离 |
| 3 | 共享服务器性能扰动 | 绝对值 ±15µs | 用相对比值 + 空闲时段 |

### 6. 结论

#### 2026-09-22 p800-kunlunxin 复验

| 层级 | 结果 |
|---|---|
| kernel | 37/37；普通 fp32 ≤5e-7，bf16 最大 3.906e-3；哨兵通过 |
| 黄金 | 397/397；extreme 相对误差 4.25e-3 |
| A1 op | `AutogradCUDA` 拦截命中；注册=直调；direct q/k/v 与可微 mask 反向通过；dq/dk/dv 梯度对照通过 |
| 应用 | mini-decoder harness 拦截 28；logits diff=0；贪心续写一致率 1.00（非真实 vLLM） |
| FlagOS 栈 | `flag_gems.only_enable(['gelu'])` 后运行应用层 | ✅ |
| 守卫 | 元数据、`cuda:1` 正向路径、CPU 拒绝、注册全通过 |
| perf gate | `ops.sdpa.p800/native.forward` 基线入库；FAIL 0 · WARN 0 |

详细复现：[p800-kunlunxin.md](p800-kunlunxin.md)。

#### 2026-09-23 mlu590 复验

| 层级 | 结果 |
|---|---|
| kernel | 37/37；fp32 1.79e-7 / fp16 4.88e-4 / bf16 3.91e-3；哨兵通过；1k D128 0.25ms |
| 黄金 | 397/397；worst 7.81e-3（bf16 bool，容差内） |
| A1 op | `AutogradPrivateUse1` 拦截；注册=直调逐位；vs 原生 4.88e-4；梯度 ≤6.1e-5 |
| 应用 | mini-decoder harness 拦截 28；logits 1.95e-3；贪心续写一致率 1.00（非真实 vLLM） |
| 守卫 | 元数据、`mlu:0` 正向路径、CPU 拒绝、注册全通过 |
| 性能 | fp16 相对原生 **1.00–1.33x**（TMO→fused overrideable） |

详细复现：[mlu590.md](mlu590.md) ·
已填样例 [sdpa_mlu590_test_report](../../../reports/examples/sdpa_mlu590_test_report.md)。

#### 2026-10-23 thead-ppu 复验

| 层级 | 结果 |
|---|---|
| kernel | 37/37；fp32 ≤3.6e-6 / fp16 ≤9.8e-4 / bf16 3.91e-3；哨兵通过；1k D128 ~0.12ms |
| tail 覆盖 | 37/37；S3072/5000/5120 尾块 ×3 seed + zeros/large/boundary；boundary 用 rel 5e-3（黄金 extreme 口径），bf16 用 parity_vs_native + 有限子集 rel |
| 黄金 | 397/397；worst 7.812e-3（bf16 float-mask，容差内）；extreme fp32 rel 4.988e-3 |
| A1 op | `AutogradCUDA` 拦截（6/7 探针命中，`inference_mode` 零命中同 #19）；注册=直调逐位；vs 原生 0.0；dq/dk/dv ≤3.91e-3；direct+mask 反向通过 |
| 应用 | mini-decoder harness 拦截 28；logits diff=0.0；top1/贪心续写一致率 1.00（非真实 vLLM） |
| 守卫 | 元数据、`cuda:6` PPU 正向路径、CPU 拒绝、注册全通过 |
| 性能 | fp16 相对原生 **1.10x**（maskless flash 分流 + `get_impl` 解析缓存；首版 efficient-only 为 4.07x 慢，已收口） |
| 一致性 | `run.py --consistency` FAIL——`ModuleNotFoundError: flag_gems`（A2/gelu 门禁在 dev 栈结构性缺证，非 sdpa/thead 缺陷；sdpa 级一致性由 op 层逐位断言覆盖） |

详细复现：[thead-ppu.md](thead-ppu.md)。

#### 2026-10-25 thead-ppu 非方阵 causal 复验（PR36 条目 4）

选型 a（实现按文档路由，取证与四平台矩阵见 [PLATFORM.md §3c-3](../PLATFORM.md)）：

| 层级 | 结果 |
|---|---|
| tail 覆盖 | `test/kernel_level_tail_thead_ppu.py thead-ppu` **88/88**（原 37 + 非方阵 causal 48 + 原生 parity 3；带 mask 改判非有限位与参考逐位一致） |
| A1 op | 非方阵 causal 经 `AutogradCUDA` 拦截、注册=直调逐位、vs 原生 **0.0**；梯度 vs CPU dq 1.22e-4 / dk 1.26e-4 / dv 1.92e-3（旧 `Sq==Skv` 门梯度差 4.68，已拆） |
| kernel | `test/kernel_level.py thead-ppu` 37/37 无回退；黄金 **397/397**（worst 7.812e-3，与交付时持平） |
| 应用/守卫 | `example.py thead-ppu` 三层全绿；`probes/guard_check.py thead-ppu` 全过 |
| 回归口径 | `tests/unit` 46/46；三索引 `--check` 全绿；`git diff --check` 干净 |

#### 总结论

kernel 层/框架层/应用层/黄金/性能五线全绿（ascend910 · p800-kunlunxin ·
mlu590 · thead-ppu 四平台），正确性与拦截机制均有实验证链；性能定位
清晰（thead 首版倒挂已定位到"非同 kernel 委托 + 未缓存路由"并收口）。
**建议合入**（真实 vLLM 场景与 FlagGems 三方对比待环境具备后补验；
MLU/PPU 侧 quirks 已声明）。

</details>
