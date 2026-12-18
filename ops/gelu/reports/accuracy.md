# gelu · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>FlagGems 5.3.5 CANN pow 修复实现复用（none/tanh 前反向; 双键注册） | [thead-ppu](thead/thead-ppu/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约）<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>Triton 自研（#11/#15 防护 + geluFIX 写法规约） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>P800 native 委托与组合实现，Triton 显式可选 | — | — | — |
| 黄金 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](thead/thead-ppu/accuracy.md)<br>triton: &#91;gelu:triton@cuda:6&#93; 150/150 PASS, worst=9.766e-04；native: &#91;gelu:nati…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>native 公共判据 143/144，BF16 tanh 反向保留 1 ULP 特例；Triton 144/144，ULP 对照 92/92。 | — | — | — |
| 精度 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/accuracy.md)<br>fp16 max_abs=0.000122070、rel=0.0000259551；bf16 max_abs=0.0000152588、rel=0.000… | [thead-ppu](thead/thead-ppu/accuracy.md)<br>triton: &#91;gelu:triton@cuda:6&#93; 150/150 PASS, worst=9.766e-04；native: &#91;gelu:nati…<br><br>[thead-ppu-c2](thead/thead-ppu-c2/accuracy.md)<br>tiny-Llama 和 tiny-GPT-2 双跑各两条、每条16个生成 token 逐位一致；未提供局部浮点最大误差。 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>native 公共判据 143/144，BF16 tanh 反向保留 1 ULP 特例；Triton 144/144，ULP 对照 92/92。 | — | — | — |
| 端到端 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 0，GPT-2 生成 34 / engine总 36。生成窗… | [thead-ppu](thead/thead-ppu/e2e.md)<br>BF16 小型 FFN 基线与注入对照，logits 差为 0，Top-1 一致<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>2026-12-01 双模型 token 逐位一致；tiny-Llama 生成窗 0 / worker总 0 次，tiny-GPT-2 生成窗 34 /… | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 小模型样例，输出与适用梯度对照通过。未验证真实引擎 C2。 | — | — | — |
| 证据等级 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/e2e.md)<br>C2 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](thead/thead-ppu-c2/e2e.md)<br>C2 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>PASS | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>PASS | — | — | — |
| 随包发布 | [ascend910-c2-vllm](ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 精度分册: gelu（2026-11-25/27）

### 容差依据（docs/acceptance.md 唯一权威表）

- pointwise 有界输出 → abs: fp32=1e-5(2e-5) / fp16|bf16=1e-2
- GEMM/乘加放大形态 → rel: 5e-2（除以 max|ref|）
- 参考改为独立 fp64；FlagFix 负尾反例用
  `python3 script/check_accuracy.py --impl triton --device cuda:6 --flagfix-replay`
  逐项重放，`none/tanh × forward/backward` 分别记 PASS/FAIL。

### FlagFix 负尾重放（真机 cuda:6, 2026-11-27）

```
none/forward:   PASS err=3.730008302e-09
none/backward:  PASS err=6.138343167e-10
tanh/forward:   PASS err=4.160485151e-11
tanh/backward:  PASS err=3.884027822e-10
[gelu:triton@cuda:6] flagfix 4/4 PASS
```

判定使用独立 fp64 参考；`+inf` 仍作为 observed，不计 PASS。

#### 判据升级与置零突变回归（2026-11-30 第二轮第 3 点, head 8878bf0）

复审指正: 原始负尾 backward 分支误用前向输出作官方参考——官方梯度
max≈2.98e-8 被 atol=1e-7 吸收, 全零梯度被放过。修正: backward 官方
参考改为 `aten::gelu_backward`（与 F.gelu autograd 等价）, 判据按
参考量级设定（atol = max|官方梯度| × 1e-5）; **置零突变回归内置脚本**
（none 路径官方梯度非零 → 全零必检出; tanh 路径官方梯度 fp32 饱和
为 0 → 如实跳过披露）; 新增可表示区变体（x/8, 4 项）。

复现命令（真武 cuda:10, 2026-11-30, 采集代码 SHA 8878bf0）:
```
CUDA_VISIBLE_DEVICES=10 python3 script/check_accuracy.py \
  --flagfix-replay --impl triton --device cuda:0
```
逐项输出:
```
FLAGFIX none/forward:  PASS official_match=True  tol=1.000e-07  rel_err=1.000e+00 abs_err=3.730e-09 all_zero=True  saturated_fp64_nonzero=2
FLAGFIX none/backward: PASS official_match=True  tol=2.325e-13  rel_err=2.712e-02 abs_err=6.138e-10 all_zero=False saturated_fp64_nonzero=8
FLAGFIX tanh/forward:  PASS official_match=True  tol=1.000e-07  rel_err=1.000e+00 abs_err=4.160e-11 all_zero=True saturated_fp64_nonzero=1
FLAGFIX tanh/backward: PASS official_match=True  tol=1.000e-300 rel_err=1.000e+00 abs_err=3.884e-10 all_zero=True saturated_fp64_nonzero=1
FLAGFIX MUTATION none: 官方梯度 max=2.980e-08 tol=2.980e-13 → 全零梯度检出=True（必须 True）
FLAGFIX MUTATION tanh: 官方梯度全零（fp32 tanh 饱和）——置零与官方语义不可区分, 突变检查跳过（披露）
FLAGFIX MUTATION zeroed-gradient: detected=True
FLAGFIX-REPR none/forward:   PASS rel_err=2.966e-07 abs_err=3.421e-08 all_zero=False
FLAGFIX-REPR none/backward:  PASS rel_err=4.384e-06 abs_err=3.576e-08 all_zero=False
FLAGFIX-REPR tanh/forward:   PASS rel_err=2.016e-07 abs_err=2.602e-08 all_zero=False
FLAGFIX-REPR tanh/backward:  PASS rel_err=1.894e-06 abs_err=4.221e-08 all_zero=False
[gelu:triton@cuda:0] flagfix 8/8 数值检查通过（另有 zeroed-gradient 突变自检 detected=True；可表示区 4 项为独立记录）
```

口径说明: 原值区（|x|≥6.08）fp32 erf 公式饱和, 官方 fp32 语义同为 ±0
（实测官方 CPU 8/8 全 ±0）——置零在该区与官方不可区分, 以官方语义
对拍 + 饱和项 fp64 量级披露; 可表示区变体（x/8）承担置零检出。
forward rel_err=1.0 为"fp32 输出 0 vs fp64 参考 -3.7e-9"的饱和项
披露, 官方 fp32 语义一致。

### 黄金校验（真机 cuda:6）

```
triton: [gelu:triton@cuda:6] 150/150 PASS, worst=9.766e-04；native: [gelu:native@cuda:6] 150/150 PASS, worst=9.766e-04
```

### 误差来源说明

- bf16 量化噪声 ~1e-2（容差档依据）; 参考实现 fp64 内部 + cast 回,
  不把量化噪声当实现误差;
- 累加型算子（无（逐 elementwise））以独立高精度参考判卷, 消除累加序噪声。

### 边界记录

- 非有限值 parity 以官方 CPU ATen 为锚（+inf 行为的平台分化见 PLATFORM.md）。


### Ascend 910（2026-12-08, issue #72）

- 黄金: 144/144 PASS, worst 1.953e-03（CPU 生成黄金, `--device npu:0`）。
- 原生 vs CPU fp64 / A1 vs 原生 / FlagGems 对照原始数据:
  `probes/out/ascend910_dense_p0_probe.json`（items.native / a1 / flaggems）。
- 边界: CANN int-pow 反例回放（当前栈未复现）+ none/tanh 前反验收。

</details>
