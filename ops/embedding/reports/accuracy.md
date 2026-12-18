# embedding · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>CANN index_select 行采集委托；Triton gather 为开发探针路径<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>C2 引擎前向调用原生 index_select，独立于 Triton gather 探针路径 | [thead-ppu](thead/thead-ppu/README.md)<br>原生 index_select 与 embedding_backward 委托<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>原生 index_select 与 embedding_backward 委托 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>原生 row-gather 与反向补偿<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>原生 row-gather 与反向补偿 | [cambricon](cambricon/cambricon/README.md)<br>原生 index_select 与 embedding_backward 委托 | — | — |
| 黄金 | [ascend910](ascend/ascend910/accuracy.md)<br>2026-09-30 历史黄金 350 PASS，data 本地生成；不据此推断当前候选栈通过<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/accuracy.md)<br>✅ 174/174，worst=0.000e+00（--impl thead-ppu，逐位判据）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>174/174，worst=0<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>本栈174/174，worst=0 | [cambricon](cambricon/cambricon/accuracy.md)<br>历史 cambricon/triton/native/torch 四实现黄金174/174，worst=0，逐位判据 | — | — |
| 精度 | [ascend910](ascend/ascend910/accuracy.md)<br>历史 kernel 20 前向与6反向 err=0，op 注册与直调逐位一致，dense/scale_freq 梯度 err=0<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/accuracy.md)<br>6条prompt各8生成token逐位一致；93个可比prompt token logprob最大差和均差均0。 | [thead-ppu](thead/thead-ppu/accuracy.md)<br>174/174，worst=0（逐位）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/accuracy.md)<br>固定 prompt_ids=&#91;1,5,6,7&#93;、seed=20260823，8个生成 token 逐位一致；局部浮点误差未记录。 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>历史三 dtype 前向20项与反向6项误差0，黄金174/174<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>本栈三dtype前反向与黄金逐位对齐 | [cambricon](cambricon/cambricon/accuracy.md)<br>174/174，worst=0（逐位） | — | — |
| 端到端 | [ascend910](ascend/ascend910/e2e.md)<br>2026-09-30 历史 nn.Embedding+TokenMLP 最小消费者，logits diff=0、top1=1.0、续写一致率1.0；无本环…<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-10-31真实引擎双跑，correctness48/measured40次消费，6/6 prompt token一致；任务 38 已按单请求范围… | [thead-ppu](thead/thead-ppu/e2e.md)<br>最小消费者范围。✅ 拦截 8 次；logits diff=0.000e+00；greedy 1.00；两级梯度 diff=0（flag_gems 缺证,…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-10-28 tiny-Llama EngineCore 记录命中 10 次，8个生成 token 与同路径基线逐位一致；原件未拆分预热和生成窗计数。 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>nn.Embedding+MLP 最小消费者基线/注入对照，logits与梯度差0，贪心一致率1.00；不含本栈真实引擎<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>真实 vLLM 双跑 2026-10-29（random-qwen3-tiny），输出逐位一致，embedding 命中 19 | [cambricon](cambricon/cambricon/e2e.md)<br>历史mini-decoder最小消费者，注入8次，logits与两级梯度diff=0，greedy=1.00；非真实引擎，未证明当前安装候选栈 | — | — |
| 证据等级 | [ascend910](ascend/ascend910/e2e.md)<br>C1<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C2 | [cambricon](cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | [ascend910](ascend/ascend910/README.md)<br>未声明<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | [ascend910](ascend/ascend910/README.md)<br>候选实测，尚未批准<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>安装候选 ascend910 的补充证据 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | [cambricon](cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 精度报告: embedding

### 1. 用例覆盖

判卷标准：

- CPU reference 使用独立 `index_select` 组合，不调用 `F.embedding`；
- 黄金生成时与 CPU `F.embedding` 交叉互验；
- 要求 forward 与 golden 均 bitwise equal；
- 同一套黄金数据同时用于 **p800-kunlunxin** 与 **cambricon** 两平台，
  判据均为逐位（容差 0.0）。

Forward 覆盖：

| 维度 | 值 |
|---|---|
| dtype | FP32 / FP16 / BF16 |
| index rank | 1D / 2D / 3D / empty |
| embedding dim | 8 / 80 / 512 |
| padding | none / valid padding_idx |
| index dtype | int64 / int32 |
| duplicates | 显式重复 index |
| sparse 参数 | `sparse=True` forward 与 dense forward bitwise equal |

Backward 覆盖：

| 维度 | 值 |
|---|---|
| dtype | FP32 / FP16 / BF16 |
| indices | repeated indices |
| padding | valid `padding_idx` |
| scale | `scale_grad_by_freq=False/True` |
| sparse | backward 显式拒绝 |

### 2. 结果

p800-kunlunxin：

```text
kernel forward 20/20 max_err=0
kernel backward 6/6 max_err=0
golden 174/174 max_err=0
A1 dense grad max_err=0
A1 scale_grad_by_freq grad max_err=0
application embedding grad max_err=0
```

cambricon（MLU590，同一套黄金与同一逐位判据）：

```text
kernel forward 20/20 max_err=0
kernel backward 6/6 max_err=0（含 scale_grad_by_freq，原生分支）
golden 174/174 worst=0.000e+00
A1 dense grad max_err=0 / scale grad max_err=0
application embedding grad max_err=0
```

复现：

```bash
python3 script/gen_golden.py
python3 script/check_accuracy.py --impl p800 --device cuda:1
python3 script/check_accuracy.py --impl triton --device cuda:1
python3 script/check_accuracy.py --impl native --device cuda:1
MLU_VISIBLE_DEVICES=7 python3 script/check_accuracy.py --impl cambricon --device mlu:0
```

### 3. 失败分析（如有）

无失败用例。

</details>
