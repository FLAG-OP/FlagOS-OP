# gelu · 测试

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>FlagGems 5.3.5 CANN pow 修复实现复用（none/tanh 前反向; 双键注册） | [thead-ppu](thead/thead-ppu/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约） | — | — | — | — |
| Kernel | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/test-report.md)<br>最大误差 0.0009765625，确定性与输入敏感性检查通过<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | — | — | — | — |
| Op | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/test-report.md)<br>注册、拦截与反向检查通过<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | — | — | — | — |
| Framework | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 34 / engine总 36。生成窗… | [thead-ppu](thead/thead-ppu/test-report.md)<br>小型 FFN 消费对照通过<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>真实 vLLM EngineCore 生成窗消费；tiny-Llama 0 次、tiny-GPT-2 34 次；零命中的模型仅提供路由边界。 | — | — | — | — |
| 端到端 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 34 / engine总 36。生成窗… | [thead-ppu](thead/thead-ppu/e2e.md)<br>BF16 小型 FFN 基线与注入对照，logits 差为 0，Top-1 一致<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 0 / worker总 0 次，tiny-GPT-2 生成窗 34 /… | — | — | — | — |
| 证据等级 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2 | — | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | — | — | — | — |
| 随包发布 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | — | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 测试报告: gelu（2026-11-25/26, 真机 卡 6）

### 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_err': 0.0009765625, 'sentinel': 'deterministic+sensitive', 'latency_ms': 0.1311, 'native_latency_ms':  |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::gelu@AutogradCUDA', 'intercepted_calls': 9, 'inference_mode_note': 'inference_mode 命中  |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'mini FFN (Linear+GELU+Linear, bf16, 6-step autoreg)', 'logits_diff': 0.0, 'top1_match': True,  |
| 黄金 | CPU 权威黄金真机校验 | ✅ triton: [gelu:triton@cuda:6] 150/150 PASS, worst=9.766e-04；native: [gelu:native@cuda:6] 150/150 PASS, worst=9.766e-04 |

### op 层拦截证据

```
{'ok': True, 'registered': 'aten::gelu@AutogradCUDA', 'intercepted_calls': 9, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

### 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）
- 2026-11-27 复审回归: fp64 参考、FlagFix 负尾 4/4 PASS；op 层
  tanh/边界改为按 dtype 容差判卷，不再要求与 fp64 参考逐位一致。


### 平台: ascend910（issue #72, 2026-12-08）

| 层级 | 结果 |
|---|---|
| kernel | ✅ `test/kernel_level.py ascend910`（真机同步） |
| op | ✅ `test/op_level.py ascend910`（双键拦截，inference_mode 命中 1） |
| framework | ✅ `test/framework_level.py ascend910`（mini consumer 容差对拍） |
| 黄金 | ✅ 144/144 PASS, worst 1.953e-03 |
| 性能 | 1024×1024 fp16: A1 0.122ms vs 原生 fused 0.019ms（约 6.3x；FlagGems 点式 kernel）；明细 `perf_gelu_ascend910.json` |
| C2 | C2：tiny GPT-2 生成命中 34；SmolLM2 用 SiLU 未消费 |

环境/命令/原始 JSON: [probes/ascend910_dense_p0_report.md](../../../probes/ascend910_dense_p0_report.md)。

</details>
