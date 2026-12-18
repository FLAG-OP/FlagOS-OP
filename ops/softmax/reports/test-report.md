# softmax · 测试

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>fp32 域 max/exp/sum 组合 + dtype/h2f 语义（双键注册） | [thead-ppu](thead/thead-ppu/README.md)<br>native 委托（softmax.int 重载 + 解析反向）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>native 委托（softmax.int 重载 + 解析反向） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现 | — | — | — |
| Kernel | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/test-report.md)<br>三 dtype 直调及哨兵通过，max_err=0<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'max_err': 0.0, 'sentinel': 'deterministic+sensitive', 'latency_… | — | — | — |
| Op | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/test-report.md)<br>注册/精度/反向与回退验证通过；op层拦截12次，inference_mode命中0<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'registered': 'aten::softmax@AutogradCUDA', 'intercepted_calls':… | — | — | — |
| Framework | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 3，GPT-2 生成 0 / engine总 3。生成 hi… | [thead-ppu](thead/thead-ppu/test-report.md)<br>bf16 mini-attention softmax(scores) 基线/注入 out_diff=0，continuation_match=True<br><br>[thead-ppu-c2](thead/thead-ppu-c2/test-report.md)<br>两模型各有 4 次预热调用，生成阶段均为零命中 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/test-report.md)<br>{'ok': True, 'consumer': 'mini-attention softmax(scores) (bf16)', 'out_diff':… | — | — | — |
| 端到端 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 3，GPT-2 生成 0 / engine总 3。生成 hi… | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 mini-attention softmax(scores) 基线/注入 out_diff=0，continuation_mat…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-12-01 复测仅确认路由边界。两模型各有 4 次预热调用，生成阶段均为零命中 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
| 证据等级 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2-routing-boundary | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2-routing-boundary | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>PASS | — | — | — |
| 随包发布 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 测试报告: softmax（2026-11-25/26, 真机 卡 6）

### 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_err': 0.0, 'sentinel': 'deterministic+sensitive', 'latency_ms': 61.6605, 'native_latency_ms': 61.6609, |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::softmax@AutogradCUDA', 'intercepted_calls': 12, 'inference_mode_note': 'inference_mode |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'mini-attention softmax(scores) (bf16)', 'out_diff': 0.0, 'continuation_match': True, 'grad_max |
| 黄金 | CPU 权威黄金真机校验 | ✅ native: softmax: native @ cuda:6 24 / 24 PASS, worst=3.576e-07 |

### op 层拦截证据

```
{'ok': True, 'registered': 'aten::softmax@AutogradCUDA', 'intercepted_calls': 12, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

### 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）


### 平台: ascend910（issue #72, 2026-12-08）

| 层级 | 结果 |
|---|---|
| kernel | ✅ `test/kernel_level.py ascend910`（真机同步） |
| op | ✅ `test/op_level.py ascend910`（双键拦截，inference_mode 命中 1） |
| framework | ✅ `test/framework_level.py ascend910`（mini consumer 容差对拍） |
| 黄金 | ✅ 24/24 PASS, worst 3.815e-06 |
| 性能 | 1024×1024 fp16: A1 0.093ms vs 原生 fused 0.017ms（约 5.5x）；明细 `perf_softmax_ascend910.json` |
| C2 | C2-routing-boundary：warmup 命中 3、生成 0；引擎内定向探针 rel ~1e-5 |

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
| kernel | 多 shape×三 dtype + dtype=fp32 转换 + 边界 + 哨兵 | ✅ max_err 0.0 |
| op | softmax.int 重载注册/拦截 + inference_mode 边界 | ✅ 拦截 12 次 |
| framework | mini-attention softmax consumer 双跑 | ✅ out diff 0.0; grad diff 1.2e-7; 注入 6 次 |

#### 黄金校验（profile p800-kunlunxin-gems5）

```
[softmax:native@cuda:1] 24 / 24 PASS, worst=4.768e-07
```

一键三层存档: [example_p800-kunlunxin.log](example_p800-kunlunxin.log)；性能: [perf_softmax_p800-kunlunxin.json](perf_softmax_p800-kunlunxin.json)。

</details>
