# sdpa_math · 端到端

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBacken…<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>Triton exact-P kernel（黄金/直调路径）；C2 引擎路径 = torch 组合 + FlagOSMathAttentionBacken… | [thead-ppu](thead/thead-ppu/README.md)<br>flash/efficient 分流 O/LSE 加 exact-P 重建<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>历史 C2 使用 torch_level ATen 组合（SDPA_MATH_IMPL=torch）；dev fast 路径独立记录 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800）<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>kernel/p800_fast_level.py 的 vendor O/LSE 加 exact-P 重建（impl=p800） | — | — | — |
| 端到端 | [ascend910](ascend/ascend910/e2e.md)<br>最小消费者 NPU 双跑，概率图最大绝对差 2.98e-8，全权重梯度最大绝对差 1.75e-10<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-10-31真实引擎三跑，同MATH路径token6/6一致；correctness1440/measured1200次消费；任务 38 已按单请… | [thead-ppu](thead/thead-ppu/e2e.md)<br>最小消费者 8/8，拦截 21 次，开发环境缺 FlagGems，跨层一致性单列缺证<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-10-28 tiny-Llama EngineCore 记录命中 20 次，8个生成 token 与同路径基线逐位一致；原件未拆分预热和生成窗计数。 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>FlagGems GELU+A1的4层mini-LLM，拦截936次，logits差0.015625，top1=0.99375，8步贪心一致；训练梯度对照通过<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>真实 vLLM 双跑 2026-10-29（random-qwen3-tiny），输出逐位一致，sdpa_math 真实 prefill 消费 8 | — | — | — |
| 证据等级 | [ascend910](ascend/ascend910/e2e.md)<br>C1<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C2 | — | — | — |
| 验收 / 审阅 | [ascend910](ascend/ascend910/README.md)<br>未声明<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>未声明 | — | — | — |
| 随包发布 | [ascend910](ascend/ascend910/README.md)<br>候选实测，尚未批准<br><br>[ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>安装候选 ascend910 的补充证据 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准<br><br>[p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

## 消费者与证据范围

按上表的环境链接查阅消费者、命中阶段、基线与注入结果。最小消费者只证明对应计算链，真实引擎以实际阶段的命中记录为准。
