# linear · 测试

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>ATen 原生组合分解复用（addmm/mm; 双键 AutogradPrivateUse1+PrivateUse1） | [thead-ppu](thead/thead-ppu/README.md)<br>native 委托（AutogradCUDA + CUDA redispatch）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>native 委托（AutogradCUDA + CUDA redispatch） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现 | — | — | — |
| Kernel | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/test-report.md)<br>三 dtype 直调及哨兵通过，max_rel_err=0.007812<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'max_rel_err': 0.007812, 'sentinel': 'deterministic+sensitive',… | — | — | — |
| Op | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/test-report.md)<br>注册/精度/反向与回退验证通过；op层拦截6次，inference_mode命中0<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'registered': 'aten::linear@AutogradCUDA', 'intercepted_calls':… | — | — | — |
| Framework | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 2057 / engine总 2178，GPT-2 生成 153 / engine总… | [thead-ppu](thead/thead-ppu/test-report.md)<br>bf16 mini FFN（Linear+GELU+Linear）基线/注入 logits_diff=0，top1_match=True<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>真实 vLLM EngineCore 生成窗消费；tiny-Llama 153 次、tiny-GPT-2 153 次；零命中的模型仅提供路由边界。 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'consumer': 'mini FFN (Linear+GELU+Linear, bf16)', 'logits_diff'… | — | — | — |
| 端到端 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 2057 / engine总 2178，GPT-2 生成 153 / engine总… | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 mini FFN（Linear+GELU+Linear）基线/注入 logits_diff=0，top1_match=True；…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 153 / worker总 171 次，tiny-GPT-2 生成窗 1… | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
| 证据等级 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>PASS | — | — | — |
| 随包发布 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 测试报告: linear（2026-11-25/26, 真机 卡 6）

### 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_rel_err': 0.007812, 'sentinel': 'deterministic+sensitive', 'latency_ms': 1.0295, 'native_latency_ms':  |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::linear@AutogradCUDA', 'intercepted_calls': 6, 'inference_mode_note': 'inference_mode 命 |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'mini FFN (Linear+GELU+Linear, bf16)', 'logits_diff': 0.0, 'top1_match': True, 'greedy_match':  |
| 黄金 | CPU 权威黄金真机校验 | ✅ native: [linear:native@cuda:6] 146/146 PASS, worst_rel=7.752e-03 |

### op 层拦截证据

```
{'ok': True, 'registered': 'aten::linear@AutogradCUDA', 'intercepted_calls': 6, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

### 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）
- 2026-11-27 复审回归: PPU `(2,4) @ weight(4,)` 对照 CPU autograd，
  输入/权重梯度最大误差 `2.9802e-8`。


### 平台: ascend910（issue #72, 2026-12-08）

| 层级 | 结果 |
|---|---|
| kernel | ✅ `test/kernel_level.py ascend910`（真机同步） |
| op | ✅ `test/op_level.py ascend910`（双键拦截，inference_mode 命中 1） |
| framework | ✅ `test/framework_level.py ascend910`（mini consumer 容差对拍） |
| 黄金 | ✅ 146/146 PASS, worst_rel 7.812e-03 |
| 性能 | fp16 1024×4096: A1 0.129ms ≈ 原生 0.127ms（逐位一致）；明细 `perf_linear_ascend910.json` |
| C2 | C2：SmolLM2 生成命中 2057 / GPT-2 153 |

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
| kernel | 多 shape×三 dtype×bias 组合 + 非连续 + 1D weight + 梯度 + 哨兵 | ✅ max_rel_err 7.8e-3（GEMM 档内）; TFLOPS 254 |
| op | AutogradCUDA 注册/拦截 + F.linear routing boundary 断言 + inference_mode 边界 | ✅ 拦截 6 次; F.linear 0 命中如实记录（torch_xmlir → hydrax） |
| framework | mini FFN consumer 基线/注入双跑（aten 宿主直调注入） | ✅ logits/grad diff 0.0; 注入 8 次 |

#### 黄金校验（profile p800-kunlunxin-gems5）

```
[linear:native@cuda:1] 146/146 PASS, worst_rel=7.812e-03
```

一键三层存档: [example_p800-kunlunxin.log](example_p800-kunlunxin.log)；性能: [perf_linear_p800-kunlunxin.json](perf_linear_p800-kunlunxin.json)。

</details>
