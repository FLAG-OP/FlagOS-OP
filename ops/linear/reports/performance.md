# linear · 性能

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>ATen 原生组合分解复用（addmm/mm; 双键 AutogradPrivateUse1+PrivateUse1） | [thead-ppu](thead/thead-ppu/README.md)<br>native 委托（AutogradCUDA + CUDA redispatch）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>native 委托（AutogradCUDA + CUDA redispatch） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现 | — | — | — |
| 性能 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/performance.md)<br>fp16 A1 0.1262 / native 0.1241 ms；bf16 A1 0.1267 / native 0.1242 ms；fp32 A1 0… | [thead-ppu](thead/thead-ppu/performance.md)<br>fp16无bias，M=K=N=4096，native列1.0308ms、torch列1.0293ms；warmup20/iters100，同步计时，非全…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/performance.md)<br>引擎生成观测 tiny-Llama baseline 0.2717s / injected 0.3377s，tiny-GPT-2 0.2717s / 0.… | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/performance.md)<br>性能数据为已归档调用延迟，不外推全部形状；详见 P800 逐条记录。 | — | — | — |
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

## 性能分册: linear（2026-11-25/26, 真机 卡 6）

### 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

### 结果（原始 JSON 为准）

```
{"M": 4096, "K": 4096, "N": 4096, "native_ms": 1.0308, "native_TFLOPS": 133.33, "torch_ms": 1.0293, "torch_TFLOPS": 133.53, "reference_ms": 4.2389, "reference_TFLOPS": 32.42, "torch_vs_native": 0.999}
{"M": 4096, "K": 4096, "N": 4096, "native_ms": 1.0302, "native_TFLOPS": 133.41, "torch_ms": 1.0272, "torch_TFLOPS": 133.8, "reference_ms": 4.2654, "reference_TFLOPS": 32.22, "torch_vs_native": 0.997}
{"M": 4096, "K": 4096, "N": 4096, "native_ms": 4.0254, "native_TFLOPS": 34.14, "torch_ms": 4.0253, "torch_TFLOPS": 34.14, "reference_ms": 4.0252, "reference_TFLOPS": 34.14, "torch_vs_native": 1.0}
```

### 判读

对照口径详见 reports/perf_*.json; 复现命令见 README。


### Ascend 910（2026-12-08, issue #72）

- fp16 1024×4096: A1 0.129ms ≈ 原生 0.127ms（逐位一致）。
- 口径: warmup 10 + iters 30 + `torch.npu.synchronize`（短采样; 共享卡绝对
  延迟有扰动）。
- 明细: `reports/perf_linear_ascend910.json`（rows 含 native/reference 对照）。
- 说明: 归约族/gelu 的 A1 组合路径慢于厂商 fused kernel, 精度达标；
  后续优化方向为厂商 fused 或 FlagGems kernel 替换。

</details>
