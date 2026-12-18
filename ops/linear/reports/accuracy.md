# linear · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>ATen 原生组合分解复用（addmm/mm; 双键 AutogradPrivateUse1+PrivateUse1） | [thead-ppu](thead/thead-ppu/README.md)<br>native 委托（AutogradCUDA + CUDA redispatch）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>native 委托（AutogradCUDA + CUDA redispatch） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现 | — | — | — |
| 黄金 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/accuracy.md)<br>146/146 PASS，worst_rel=7.752e-3<br><br>[thead-ppu-c2](thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>&#91;linear:native@cuda:1&#93; 146/146 PASS, worst_rel=7.812e-03 | — | — | — |
| 精度 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/accuracy.md)<br>fp16 max_abs=0.00000、rel=0.00000；bf16 max_abs=0.00000、rel=0.00000；fp32 max_ab… | [thead-ppu](thead/thead-ppu/accuracy.md)<br>146/146 PASS，worst_rel=7.752e-3；黄金实测记录，容差规则见精度分册，未将阈值作为误差<br><br>[thead-ppu-c2](thead/thead-ppu-c2/accuracy.md)<br>tiny-Llama 和 tiny-GPT-2 双跑各两条、每条16个生成 token 逐位一致；未提供局部浮点最大误差。 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>&#91;linear:native@cuda:1&#93; 146/146 PASS, worst_rel=7.812e-03 | — | — | — |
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

## 精度分册: linear（2026-11-25/26）

### 容差依据（docs/acceptance.md 唯一权威表）

- pointwise 有界输出 → abs: fp32=1e-5(2e-5) / fp16|bf16=1e-2
- GEMM/乘加放大形态 → rel: 5e-2（除以 max|ref|）

### 黄金校验（真机 cuda:6）

```
native: [linear:native@cuda:6] 146/146 PASS, worst_rel=7.752e-03
```

### 误差来源说明

- bf16 量化噪声 ~1e-2（容差档依据）; 参考实现 fp32 内部 + cast 回,
  不把量化噪声当实现误差;
- 累加型算子（GEMM 累加）以独立高精度参考判卷, 消除累加序噪声。

### 边界记录

- 非有限值 parity 以官方 CPU ATen 为锚（+inf 行为的平台分化见 PLATFORM.md）。


### Ascend 910（2026-12-08, issue #72）

- 黄金: 146/146 PASS, worst_rel 7.812e-03（CPU 生成黄金, `--device npu:0`）。
- 原生 vs CPU fp64 / A1 vs 原生 / FlagGems 对照原始数据:
  `probes/out/ascend910_dense_p0_probe.json`（items.native / a1 / flaggems）。
- 边界: 非连续 / 2D/3D / bias / 1D 输入均核对。

</details>
