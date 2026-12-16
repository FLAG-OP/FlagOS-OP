# sdpa · 交付总结

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](reports/ascend/ascend910/README.md)<br>Triton | [thead-ppu](reports/thead/thead-ppu/README.md)<br>flash/efficient 分流委托 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>厂商 efficient attention 委托 | [mlu590](reports/cambricon/mlu590/README.md)<br>TMO / fused overrideable 委托 | — | — |
| dtype | [ascend910](reports/ascend/ascend910/development.md)<br>历史 kernel 12 shape × fp32/fp16/bf16；仅该历史测试范围 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>历史测试表列出 fp32, fp16, bf16；具体方向、布局和容差见定位章节，不外推所有输入 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>历史测试表列出 fp32, bf16；具体方向、布局和容差见定位章节，不外推所有输入 | [mlu590](reports/cambricon/mlu590/development.md)<br>历史测试表列出 fp32, fp16, bf16；具体方向、布局和容差见定位章节，不外推所有输入 | — | — |
| shape / 布局 | [ascend910](reports/ascend/ascend910/development.md)<br>当前实现显式拒绝非方阵 causal 输入，历史直测中的普通尾块不代表该组合受支持 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>非方阵 causal 的无掩码和带掩码路径均走 efficient，包含 GQA 和非对齐 bias | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前实现拒绝非方阵 causal，历史复验不据此扩展至该输入 | [mlu590](reports/cambricon/mlu590/development.md)<br>当前实现拒绝非方阵 causal，未把其他设备的非方阵测例计入本环境 | — | — |
| 注册与分发 | [ascend910](reports/ascend/ascend910/development.md)<br>开发栈 A1 拦截 AutogradPrivateUse1，单独 PrivateUse1 无法覆盖该封装 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>历史本地 A1 用 AutogradCUDA，探针命中 6/7，inference_mode 未命中 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>A1 注册 AutogradCUDA，历史检查已拦截，注册输出与直调一致 | [mlu590](reports/cambricon/mlu590/development.md)<br>A1 注册 AutogradPrivateUse1，拦截后输出与直调逐位一致 | — | — |
| 前向 / 反向 | [ascend910](reports/ascend/ascend910/development.md)<br>与独立进程原生对照，dq、dk 最大差均为 4.9e-4，dv 为 3.9e-3 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>非方阵 causal 对 CPU 参考的梯度差 dq 1.22e-4、dk 1.26e-4、dv 1.92e-3 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>直调 q/k/v 与可微掩码反向通过，dq、dk、dv 完成梯度对照 | [mlu590](reports/cambricon/mlu590/development.md)<br>历史 A1 梯度误差不超过 6.1e-5 | — | — |
| Kernel | [ascend910](reports/ascend/ascend910/test-report.md)<br>历史 Ascend kernel 36组；后续其他平台37组不在此处合并 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>37/37；fp32 ≤3.6e-6 / fp16 ≤9.8e-4 / bf16 3.91e-3；哨兵通过；1k D128 ~0.12ms | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>37/37；普通 fp32 ≤5e-7，bf16 最大 3.906e-3；哨兵通过 | [mlu590](reports/cambricon/mlu590/test-report.md)<br>37/37；fp32 1.79e-7 / fp16 4.88e-4 / bf16 3.91e-3；哨兵通过；1k D128 0.25ms | — | — |
| Op | [ascend910](reports/ascend/ascend910/test-report.md)<br>注册后计数大于 0，与直调逐位一致，原生对照输出差 1.2e-4 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>✅ AutogradCUDA 拦截 3 次、注册=直调逐位、vs 原生 0.0、梯度过；非方阵 causal 梯度 1.22e-4/1.26e-4/1.9… | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>✅ AutogradCUDA 拦截、注册=直调、direct 与 A1 梯度通过 | [mlu590](reports/cambricon/mlu590/test-report.md)<br>✅ AutogradPrivateUse1 拦截、注册=直调(逐位)、vs 原生 4.88e-4、梯度通过 | — | — |
| Framework | [ascend910](reports/ascend/ascend910/test-report.md)<br>历史 mini-decoder 双跑拦截 28 次，logits 差 1.95e-3，续写一致率 1.00 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>mini-decoder harness 拦截 28；logits diff=0.0；top1/贪心续写一致率 1.00（非真实 vLLM） | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>mini-decoder harness 拦截 28；logits diff=0；贪心续写一致率 1.00（非真实 vLLM） | [mlu590](reports/cambricon/mlu590/test-report.md)<br>mini-decoder harness 拦截 28；logits 1.95e-3；贪心续写一致率 1.00（非真实 vLLM） | — | — |
| 黄金 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>历史 Ascend 黄金265/265；不是其他平台397组记录 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>397/397；worst 7.812e-3（bf16 float-mask，容差内）；extreme fp32 rel 4.988e-3 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>397/397；extreme 相对误差 4.25e-3 | [mlu590](reports/cambricon/mlu590/accuracy.md)<br>397/397；worst 7.81e-3（bf16 bool，容差内） | — | — |
| 精度 | [ascend910](reports/ascend/ascend910/accuracy.md)<br>36 组直测最大绝对误差 fp32 1.2e-7、fp16 9.8e-4、bf16 3.9e-3，三档均在容差内 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>✅ 397/397，worst 7.81e-3（bf16 float-mask，容差内） | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>✅ 397/397，extreme 相对误差 4.25e-3 | [mlu590](reports/cambricon/mlu590/accuracy.md)<br>✅ 397/397，worst 7.81e-3（bf16 bool，容差内） | — | — |
| 性能 | [ascend910](reports/ascend/ascend910/performance.md)<br>历史 S=2048、D=128、H=16、causal，自研 Triton 1.44 ms，原生 CANN 0.22 ms，FlagGems 直调 25.… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>历史基线；ops.sdpa.native.forward=0.104098 ms（2026-10-24T09:27:28.947533+00:00）；op… | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.sdpa.native.forward=0.167775 ms（2026-09-23T16:32:53.144575+00:00）；op… | [mlu590](reports/cambricon/mlu590/performance.md)<br>历史 fp16 相对原生为 1.00 至 1.33 倍，限 TMO 转 fused overrideable 的复验样例 | — | — |
| 端到端 | [ascend910](reports/ascend/ascend910/e2e.md)<br>轻量 mini-decoder 对照续写一致率 1.00，验证范围为最小消费者，未验证真实 vLLM | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits diff=0.0；top1/贪心续写一致率 1.00（非真实 vLLM） | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits diff=0；贪心续写一致率 1.00（非真实 vLLM） | [mlu590](reports/cambricon/mlu590/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits 1.95e-3；贪心续写一致率 1.00（非真实 vLLM） | — | — |
| 证据等级 | [ascend910](reports/ascend/ascend910/e2e.md)<br>C1 | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [mlu590](reports/cambricon/mlu590/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | [ascend910](reports/ascend/ascend910/README.md)<br>未声明 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>未声明 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [mlu590](reports/cambricon/mlu590/README.md)<br>未声明 | — | — |
| 随包发布 | [ascend910](reports/ascend/ascend910/README.md)<br>候选实测，尚未批准 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>候选实测环境 thead-ppu-c2，尚未批准 | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [mlu590](reports/cambricon/mlu590/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 算子总体报告: sdpa（scaled_dot_product_attention）

> **职责与证据等级**：本页是当前验证矩阵和性能摘要；`README.md` 负责入口与使用方式，
> `PLATFORM.md` 负责平台绑定，`reports/` 是带日期的实验记录/原始数据。Ascend 数字
> 若标为历史则不替代 P800/MLU 当前结论；外部论文参照与作废数据不属于当前基线。

| 项 | 值 |
|---|---|
| 算子 | `aten::scaled_dot_product_attention`（SDPA / flash-attention 族） |
| 语义 | [reference.py](reference.py)（fp32 内部、GQA、causal、bool/float mask） |
| 路线 | A1 aten 拦截；平台实现由 [kernel/triton_level.py](kernel/triton_level.py) facade 分发 |
| 硬件平台 | **4 个**：ascend910（Triton）· p800-kunlunxin（厂商委托 + fp32 补偿）· mlu590（TMO+fused 委托）· thead-ppu（flash/efficient 分流） |
| 状态 | 2026-10-23: thead-ppu 三层 + 黄金全绿（1.10x 原生，倒挂已收口）；2026-09-23: MLU590 全绿；2026-09-22: P800 全绿 |

### 实现矩阵

| 平台 | 级别 | 文件 | 状态 | 备注 |
|---|---|---|---|---|
| ascend910 | Triton | [kernel/backends/ascend910.py](kernel/backends/ascend910.py) | ✅ | online-softmax two-pass、causal 截断、GQA/双 mask/尾块 |
| p800-kunlunxin | 厂商 kernel 委托 | [kernel/backends/p800_kunlunxin.py](kernel/backends/p800_kunlunxin.py) | ✅ | fp16/bf16 直调 efficient attention；fp32 走 ATen 组合 + bmm workaround |
| mlu590 | 厂商 kernel 委托 | [kernel/backends/mlu590.py](kernel/backends/mlu590.py) | ✅ | TMO FA（半精度）→ fused overrideable；math/FlagGems 兜底 |
| thead-ppu | 厂商 kernel 委托 | [thead_ppu.py](kernel/backends/thead_ppu.py) | ✅ | maskless flash / masked efficient；非方阵 causal → efficient；fp32 走 ATen 组合 |
| 通用 | torch | [kernel/torch_level.py](kernel/torch_level.py) | ✅ | 第二判卷人 / 对照 |
| 硬件级 | — | [kernel/hardware_level/README.md](kernel/hardware_level/README.md) | ⬜ 置空 | P800 硬件 SDK 不在当前容器；XMLIR/Triton 试验仍显著慢于厂商 kernel |

### thead-ppu 验证矩阵

| 层级 | 命令 / 入口 | 结果 |
|---|---|---|
| kernel | `python3 test/kernel_level.py thead-ppu` | ✅ 37/37，最大误差 3.91e-3（bf16），哨兵通过，1k D128 ~0.12ms |
| tail 覆盖 | `test/kernel_level_tail_thead_ppu.py thead-ppu` | ✅ 88/88（尾块 × 3 seed + zeros/large/boundary + 非方阵 causal 48 例与原生 parity 3 例，PR36 条目 4） |
| 黄金 | `python3 script/check_accuracy.py --impl triton --device cuda:6` | ✅ 397/397，worst 7.81e-3（bf16 float-mask，容差内） |
| op | `python3 test/op_level.py thead-ppu` | ✅ AutogradCUDA 拦截 3 次、注册=直调逐位、vs 原生 0.0、梯度过；非方阵 causal 梯度 1.22e-4/1.26e-4/1.92e-3 |
| 应用 | `python3 test/framework_level.py thead-ppu` | ✅ mini-decoder 拦截 28 次，logits diff=0.0，续写一致率 1.00 |
| 守卫 | `python3 probes/guard_check.py thead-ppu` | ✅ 元数据 / PPU 路径 / CPU 拒绝 / 注册 |
| perf gate | `scripts/perf_run.py --device thead-ppu --pattern ops.sdpa` | ✅ thead/native 用例入库（0.114/0.104 ms，1.10x），FAIL 0 · WARN 0 |

复现报告与坑位：[reports/thead-ppu.md](reports/thead-ppu.md)。

### mlu590 验证矩阵

| 层级 | 命令 / 入口 | 结果 |
|---|---|---|
| kernel | `python3 test/kernel_level.py mlu590` | ✅ 37/37，最大误差 3.91e-3（bf16），哨兵通过，1k D128 0.25ms |
| 黄金 | `python3 script/check_accuracy.py --impl triton --device mlu:0` | ✅ 397/397，worst 7.81e-3（bf16 bool，容差内） |
| op | `python3 test/op_level.py mlu590` | ✅ AutogradPrivateUse1 拦截、注册=直调(逐位)、vs 原生 4.88e-4、梯度通过 |
| 应用 | `python3 test/framework_level.py mlu590` | ✅ mini-decoder 拦截 28 次，logits diff=1.95e-3，续写一致率 1.00 |
| 守卫 | `python3 probes/guard_check.py mlu590` | ✅ 元数据 / mlu 路径 / CPU 拒绝 / 注册 |

复现报告与坑位：[reports/mlu590.md](reports/mlu590.md)。

### mlu590 fp16 性能采样

数据：[perf_fp16_mlu590.json](reports/perf_fp16_mlu590.json)
（warmup=20，iters=100；speedup = native/ours，**>1 表示 ours 更快**）。

| shape | ours | Python F.sdpa | FlagGems | speedup=F/ours |
|---|---:|---:|---:|---:|
| prefill 1k D64 | 0.227ms | 0.301ms | 2.915ms | **1.33x** |
| prefill 1k D128 | 0.283ms | 0.363ms | 3.666ms | **1.28x** |
| prefill 2k D128 | 0.351ms | 0.445ms | 8.088ms | **1.27x** |
| prefill 4k D128 | 0.727ms | 0.902ms | 26.628ms | **1.24x** |
| GQA 1k D128 | 0.366ms | 0.442ms | 5.176ms | **1.21x** |
| decode D128 | 0.225ms | 0.224ms | 1.989ms | **1.00x** |

路径：半精度走 TMO FA（失败则 fused overrideable）；fp32 走
overrideable。与原生常逐位/亚 ulp 一致；FlagGems Triton 慢 10-40x。

### p800-kunlunxin 验证矩阵

| 层级 | 命令 / 入口 | 结果 |
|---|---|---|
| kernel | `python3 test/kernel_level.py p800-kunlunxin` | ✅ 37/37，最大误差 3.906e-3（bf16），哨兵通过 |
| 黄金 | `python3 script/check_accuracy.py --impl triton --device cuda:1` | ✅ 397/397，extreme 相对误差 4.25e-3 |
| op | `python3 test/op_level.py p800-kunlunxin` | ✅ AutogradCUDA 拦截、注册=直调、direct 与 A1 梯度通过 |
| 应用 | `python3 test/framework_level.py p800-kunlunxin` | ✅ mini-decoder 拦截 28 次，logits diff=0，续写一致率 1.00 |
| 守卫 | `python3 probes/guard_check.py p800-kunlunxin` | ✅ 元数据 / CUDA 路径 / CPU 拒绝 / 注册 |
| perf gate | `scripts/perf_run.py --device p800-kunlunxin --pattern ops.sdpa` | ✅ P800/native 两条用例入库，FAIL 0 · WARN 0 |

复现报告与坑位：[reports/p800-kunlunxin.md](reports/p800-kunlunxin.md)。

### 关键数字

数据：[perf_fp16_p800-kunlunxin.json](reports/perf_fp16_p800-kunlunxin.json)
（warmup=20，iters=100；加速比 = baseline 延时 / ours 延时，>1 更快）。

| shape | ours | Python F.sdpa | FlagGems | 加速比 = F.sdpa/ours |
|---|---:|---:|---:|---:|
| prefill 1k D64 | 0.1484ms | 0.1655ms | 0.3120ms | **1.115x** |
| prefill 1k D128 | 0.1442ms | 0.1574ms | 0.3606ms | **1.092x** |
| prefill 2k D128 | 0.2584ms | 0.2941ms | 1.3283ms | **1.138x** |
| prefill 4k D128 | 0.6632ms | 0.6796ms | 4.3990ms | **1.025x** |
| GQA 1k D128 | 0.1884ms | 0.2045ms | 0.5667ms | **1.085x** |
| decode D128 | 0.1132ms | 0.1270ms | 0.1611ms | **1.122x** |

#### FA2 协议下的 A100 论文参照

同 `batch×S=16k`、causal、fp16 协议；A100 为 FlashAttention-2 论文图表
读数换算，**非同机复测、仅外部参照，不是本仓库性能基线**。P800 每次读取一个输出元素强制执行完成。

| 场景 | P800 ours | A100·FA2 | P800/A100 延时 |
|---|---:|---:|---:|
| D64 S=2k | 2.156ms | ~0.785ms | **2.75x 慢** |
| D64 S=8k | 7.040ms | ~2.894ms | **2.43x 慢** |
| D128 S=1k | 0.789ms | ~0.344ms | **2.30x 慢** |
| D128 S=4k | 2.312ms | ~1.195ms | **1.94x 慢** |
| D128 S=8k | 4.404ms | ~2.340ms | **1.88x 慢** |

结论：在当前栈上，直接选择底层 efficient attention 是合理交付；
自写 Triton 需先解决 XMLIR Triton 编译/launch 稳定性，不应为了
“实现语言必须是 Triton”放弃厂商成熟 kernel。

### 结论与遗留

Ascend 三层验证、黄金 265/265、性能对标与根因分析保持有效，详见
[reports/accuracy.md](reports/accuracy.md)、
[reports/performance.md](reports/performance.md)、
[reports/perf_analysis.md](reports/perf_analysis.md)。
thead-ppu 为第四个交付平台：flash/efficient 分流后 1.10x 原生，
遗留（bf16 非对齐 kv_pad 2026-10-24 T4 已补验收口、inference_mode
零命中、FlagGems 缺证）见
[reports/thead-ppu.md](reports/thead-ppu.md) §8。

### 交付物清单

| 交付物 | 位置 |
|---|---|
| 平台绑定清单 | [PLATFORM.md](PLATFORM.md) |
| 多平台合并指南 | [MERGE.md](MERGE.md) |
| P800 复现报告 | [reports/p800-kunlunxin.md](reports/p800-kunlunxin.md) |
| P800 direct Triton 探针 | [reports/p800-triton-probe.md](reports/p800-triton-probe.md) |
| P800 自研固定调度实验 | [reports/p800-custom-schedule.md](reports/p800-custom-schedule.md) |
| MLU590 复现报告 | [reports/mlu590.md](reports/mlu590.md) |
| MLU590 测试报告（已填样例） | [reports/examples/sdpa_mlu590_test_report.md](../../reports/examples/sdpa_mlu590_test_report.md) |
| MLU590 开发报告 | [reports/examples/sdpa_mlu590_report.md](../../reports/examples/sdpa_mlu590_report.md) |
| thead-ppu 复现报告 | [reports/thead-ppu.md](reports/thead-ppu.md) |
| Ascend 开发报告 | [reports/development.md](reports/development.md) |
| Ascend 测试报告 | [reports/test-report.md](reports/test-report.md) |
| Ascend 精度 / 性能分册 | [reports/accuracy.md](reports/accuracy.md) / [reports/performance.md](reports/performance.md) |
| 性能 JSON | [reports/](reports/) 下 `perf_fp16_{p800-kunlunxin,mlu590,thead-ppu}.json` |

</details>
