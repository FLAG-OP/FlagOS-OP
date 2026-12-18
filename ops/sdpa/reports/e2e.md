# sdpa · 端到端

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>Triton | [thead-ppu](thead/thead-ppu/README.md)<br>flash/efficient 分流委托 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>厂商 efficient attention 委托 | [mlu590](cambricon/mlu590/README.md)<br>TMO / fused overrideable 委托 | — | — |
| 端到端 | [ascend910](ascend/ascend910/e2e.md)<br>轻量 mini-decoder 对照续写一致率 1.00，验证范围为最小消费者，未验证真实 vLLM | [thead-ppu](thead/thead-ppu/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits diff=0.0；top1/贪心续写一致率 1.00（非真实 vLLM） | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits diff=0；贪心续写一致率 1.00（非真实 vLLM） | [mlu590](cambricon/mlu590/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits 1.95e-3；贪心续写一致率 1.00（非真实 vLLM） | — | — |
| 证据等级 | [ascend910](ascend/ascend910/e2e.md)<br>C1 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [mlu590](cambricon/mlu590/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | [ascend910](ascend/ascend910/README.md)<br>未声明 | [thead-ppu](thead/thead-ppu/README.md)<br>未声明 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [mlu590](cambricon/mlu590/README.md)<br>未声明 | — | — |
| 随包发布 | [ascend910](ascend/ascend910/README.md)<br>候选实测，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>候选实测环境 thead-ppu-c2，尚未批准 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [mlu590](cambricon/mlu590/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

## 消费者与证据范围

按上表的环境链接查阅消费者、命中阶段、基线与注入结果。最小消费者只证明对应计算链，真实引擎以实际阶段的命中记录为准。
