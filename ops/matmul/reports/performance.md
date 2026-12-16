# matmul · 性能

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>分形态 dot/mv/mm/bmm 组合复用厂商 GEMM（双键注册） | [thead-ppu](thead/thead-ppu/README.md)<br>native 委托（分形态组合反向）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>native 委托（分形态组合反向） | — | — | — | — |
| 性能 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/performance.md)<br>2d/fp16 A1 0.0658 / native 0.0653 ms；2d/fp32 A1 0.2109 / native 0.2101 ms；bro… | [thead-ppu](thead/thead-ppu/performance.md)<br>fp16 M=K=N=4096，native_impl 1.0394ms、native_direct 1.0391ms；warmup20/iters100…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/performance.md)<br>模型级基线 / 注入用时（秒）为 tiny-llama 0.2717 / 0.3377，tiny-gpt2 0.2717 / 0.4448，生成阶段未消费… | — | — | — | — |
| 端到端 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 10，GPT-2 生成 0 / engine总 10。生成… | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 mini-attention（QK^T/AV）基线/注入 out_diff=0，continuation_match=True；…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-12-01 复测仅确认路由边界。两模型的 worker 和生成阶段均为零命中，独立定向探针逐位相等 | — | — | — | — |
| 证据等级 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2-routing-boundary | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2-routing-boundary | — | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | — | — | — | — |
| 随包发布 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | — | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 性能分册: matmul（2026-11-25/26, 真机 卡 6）

### 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

### 结果（原始 JSON 为准）

```
{"M": 4096, "K": 4096, "N": 4096, "native_impl_ms": 1.0394, "native_impl_TFLOPS": 132.22, "native_direct_ms": 1.0391, "native_direct_TFLOPS": 132.26, "reference_ms": 4.2391, "reference_TFLOPS": 32.42}
{"M": 4096, "K": 4096, "N": 4096, "native_impl_ms": 1.0395, "native_impl_TFLOPS": 132.21, "native_direct_ms": 1.0397, "native_direct_TFLOPS": 132.19, "reference_ms": 4.2657, "reference_TFLOPS": 32.22}
{"M": 4096, "K": 4096, "N": 4096, "native_impl_ms": 4.0248, "native_impl_TFLOPS": 34.15, "native_direct_ms": 4.0248, "native_direct_TFLOPS": 34.15, "reference_ms": 4.0247, "reference_TFLOPS": 34.15}
```

### 判读

对照口径详见 reports/perf_*.json; 复现命令见 README。


### Ascend 910（2026-12-08, issue #72）

- 2D fp16 0.066ms ≈ 原生 0.065ms；广播 0.081ms vs 0.025ms（bmm 展开开销）。
- 口径: warmup 10 + iters 30 + `torch.npu.synchronize`（短采样; 共享卡绝对
  延迟有扰动）。
- 明细: `reports/perf_matmul_ascend910.json`（rows 含 native/reference 对照）。
- 说明: 归约族/gelu 的 A1 组合路径慢于厂商 fused kernel, 精度达标；
  后续优化方向为厂商 fused 或 FlagGems kernel 替换。

</details>
