# native_layer_norm · 测试

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>同式组合三元组（mean/rstd fp32）+ 原生反向（双键注册） | [thead-ppu](thead/thead-ppu/README.md)<br>native 委托（native_layer_norm_backward 反向）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>native 委托（native_layer_norm_backward 反向） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现 | — | — | — |
| Kernel | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/test-report.md)<br>三 dtype 直调及哨兵通过，max_err=0.001953125<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'max_err': 0.0004882812, 'sentinel': 'deterministic+sensitive',… | — | — | — |
| Op | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/test-report.md)<br>注册/精度/反向与回退验证通过；op层拦截4次，inference_mode命中0<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'registered': 'aten::native_layer_norm@AutogradCUDA', 'intercept… | — | — | — |
| Framework | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 0 / engine总 0。生成 hi… | [thead-ppu](thead/thead-ppu/test-report.md)<br>bf16 pre-LN block（LN+Linear+GELU+Linear）基线/注入 logits_diff=0，greedy_match=True<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>真实 vLLM EngineCore 生成窗消费；tiny-Llama 0 次、tiny-GPT-2 85 次；零命中的模型仅提供路由边界。 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'consumer': 'pre-LN block (LN+Linear+GELU+Linear, bf16)', 'logit… | — | — | — |
| 端到端 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 0 / engine总 0。生成 hi… | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 pre-LN block（LN+Linear+GELU+Linear）基线/注入 logits_diff=0，greedy_ma…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 0 / worker总 0 次，tiny-GPT-2 生成窗 85 /… | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
| 证据等级 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2-routing-boundary | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>PASS | — | — | — |
| 随包发布 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 测试报告: native_layer_norm（2026-11-25/26, 真机 卡 6）

### 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_err': 0.001953125, 'sentinel': 'deterministic+sensitive', 'latency_ms': 0.0383, 'native_latency_ms': 0 |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::native_layer_norm@AutogradCUDA', 'intercepted_calls': 4, 'public_layer_norm_hits': 1,  |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'pre-LN block (LN+Linear+GELU+Linear, bf16)', 'logits_diff': 0.0, 'greedy_match': True, 'grad_m |
| 黄金 | CPU 权威黄金真机校验 | ✅ native: native_layer_norm: native @ cuda:6 24 / 24 PASS, worst=4.883e-04 |

### op 层拦截证据

```
{'ok': True, 'registered': 'aten::native_layer_norm@AutogradCUDA', 'intercepted_calls': 4, 'public_layer_norm_hits': 1, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

### 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）
- 2026-11-27 复审回归: 冻结非单位 weight、仅 input 需梯度时，PPU
  input grad 对照 CPU 误差 `7.1526e-7`。


### 平台: ascend910（issue #72, 2026-12-08）

| 层级 | 结果 |
|---|---|
| kernel | ✅ `test/kernel_level.py ascend910`（真机同步） |
| op | ✅ `test/op_level.py ascend910`（双键拦截，inference_mode 命中 1） |
| framework | ✅ `test/framework_level.py ascend910`（mini consumer 容差对拍） |
| 黄金 | ✅ 24/24 PASS, worst 2.441e-04 |
| 性能 | 1024×1024 fp16: A1 0.158ms vs 原生 0.025ms（约 6.3x）；明细 `perf_native_layer_norm_ascend910.json` |
| C2 | C2-routing-boundary：引擎生成窗口 0（公开入口被 A1 拦截走组合）；引擎内直调探针可调通 |

环境/命令/原始 JSON: [probes/ascend910_dense_p0_report.md](../../../probes/ascend910_dense_p0_report.md)。

</details>

<details>
<summary>P800 交付记录（PR #68）</summary>

### 平台 2: p800-kunlunxin-gems5（issue #64, 2026-11-30, 真机物理 XPU2）

> 环境: `flagos-p800-gems5-vllm0202-dev`（check_env 9/9）; profile
> `p800-kunlunxin-gems5`, `cuda:1` = 物理 XPU2。前置取证:
> probes/p800_dense_sparse_probe.py（PR for issue #65 分支）。

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 三返回值（out/mean/rstd）对拍 + 多 shape 三 dtype + bf16 双线判卷 | ✅ |
| op | 注册/拦截 + 公开 layer_norm 分解落点 + inference_mode 边界 | ✅ 拦截 4 次 + 公开 API 分解命中 1 |
| framework | pre-LN block consumer（LN+Linear+GELU+Linear）双跑 | ✅ logits/grad diff 0.0; 注入 8 次 |

#### 黄金校验（profile p800-kunlunxin-gems5）

```
[native_layer_norm:native@cuda:1] 24 / 24 PASS, worst=4.883e-04
```

一键三层存档: [example_p800-kunlunxin.log](example_p800-kunlunxin.log)；性能: [perf_native_layer_norm_p800-kunlunxin.json](perf_native_layer_norm_p800-kunlunxin.json)。

</details>
