# _softmax · 性能

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>fp32 域 max/exp/sum 原语组合（双键注册） | [thead-ppu](thead/thead-ppu/README.md)<br>native 委托（原语 + 解析反向）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>native 委托（原语 + 解析反向） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现 | — | — | — |
| 性能 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/performance.md)<br>fp16 A1 0.0995 / native 0.0191 ms；bf16 A1 0.0913 / native 0.0181 ms；fp32 A1 0… | [thead-ppu](thead/thead-ppu/performance.md)<br>fp16 shape=&#91;8,32,2048,2048&#93;，native_impl 4.1585ms、native_direct 4.1586ms；warmu…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/performance.md)<br>模型级基线 / 注入用时（秒）为 tiny-llama 0.2717 / 0.3377，tiny-gpt2 0.2717 / 0.4448，生成阶段未消费… | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/performance.md)<br>性能数据为已归档调用延迟，不外推全部形状；详见 P800 逐条记录。 | — | — | — |
| 端到端 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 0 / engine总 0。生成 hi… | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 mini-attention经aten::_softmax消费，out_diff=0，continuation_match=Tr…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-12-01 复测仅确认路由边界。两模型各有 4 次预热调用，生成阶段均为零命中 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
| 证据等级 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2-routing-boundary | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2-routing-boundary | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>PASS | — | — | — |
| 随包发布 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 性能分册: _softmax（2026-11-25/26, 真机 卡 6）

### 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

### 结果（原始 JSON 为准）

```
{"case": [8, 32, 2048, 2048], "native_impl_ms": 4.1585, "native_impl_GBps": 1032.82, "native_direct_ms": 4.1586, "native_direct_GBps": 1032.79, "reference_ms": 27.7738, "reference_GBps": 154.64}
{"case": [8, 32, 2048, 2048], "native_impl_ms": 4.1666, "native_impl_GBps": 1030.82, "native_direct_ms": 4.1657, "native_direct_GBps": 1031.03, "reference_ms": 28.7247, "reference_GBps": 149.52}
{"case": [8, 32, 2048, 2048], "native_impl_ms": 4.5578, "native_impl_GBps": 1884.65, "native_direct_ms": 4.7949, "native_direct_GBps": 1791.48, "reference_ms": 19.8607, "reference_GBps": 432.51}
```

### 判读

对照口径详见 reports/perf_*.json; 复现命令见 README。


### Ascend 910（2026-12-08, issue #72）

- 1024×1024 fp16: A1 0.081ms vs 原生 0.016ms（约 5x）。
- 口径: warmup 10 + iters 30 + `torch.npu.synchronize`（短采样; 共享卡绝对
  延迟有扰动）。
- 明细: `reports/perf__softmax_ascend910.json`（rows 含 native/reference 对照）。
- 说明: 归约族/gelu 的 A1 组合路径慢于厂商 fused kernel, 精度达标；
  后续优化方向为厂商 fused 或 FlagGems kernel 替换。

</details>
