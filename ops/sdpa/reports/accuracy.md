# sdpa · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>Triton | [thead-ppu](thead/thead-ppu/README.md)<br>flash/efficient 分流委托 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>厂商 efficient attention 委托 | [mlu590](cambricon/mlu590/README.md)<br>TMO / fused overrideable 委托 | — | — |
| 黄金 | [ascend910](ascend/ascend910/accuracy.md)<br>历史 Ascend 黄金265/265；不是其他平台397组记录 | [thead-ppu](thead/thead-ppu/accuracy.md)<br>397/397；worst 7.812e-3（bf16 float-mask，容差内）；extreme fp32 rel 4.988e-3 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>397/397；extreme 相对误差 4.25e-3 | [mlu590](cambricon/mlu590/accuracy.md)<br>397/397；worst 7.81e-3（bf16 bool，容差内） | — | — |
| 精度 | [ascend910](ascend/ascend910/accuracy.md)<br>36 组直测最大绝对误差 fp32 1.2e-7、fp16 9.8e-4、bf16 3.9e-3，三档均在容差内 | [thead-ppu](thead/thead-ppu/accuracy.md)<br>✅ 397/397，worst 7.81e-3（bf16 float-mask，容差内） | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>✅ 397/397，extreme 相对误差 4.25e-3 | [mlu590](cambricon/mlu590/accuracy.md)<br>✅ 397/397，worst 7.81e-3（bf16 bool，容差内） | — | — |
| 端到端 | [ascend910](ascend/ascend910/e2e.md)<br>轻量 mini-decoder 对照续写一致率 1.00，验证范围为最小消费者，未验证真实 vLLM | [thead-ppu](thead/thead-ppu/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits diff=0.0；top1/贪心续写一致率 1.00（非真实 vLLM） | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits diff=0；贪心续写一致率 1.00（非真实 vLLM） | [mlu590](cambricon/mlu590/e2e.md)<br>最小消费者范围。mini-decoder harness 拦截 28；logits 1.95e-3；贪心续写一致率 1.00（非真实 vLLM） | — | — |
| 证据等级 | [ascend910](ascend/ascend910/e2e.md)<br>C1 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [mlu590](cambricon/mlu590/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | [ascend910](ascend/ascend910/README.md)<br>未声明 | [thead-ppu](thead/thead-ppu/README.md)<br>未声明 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [mlu590](cambricon/mlu590/README.md)<br>未声明 | — | — |
| 随包发布 | [ascend910](ascend/ascend910/README.md)<br>候选实测，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>候选实测环境 thead-ppu-c2，尚未批准 | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [mlu590](cambricon/mlu590/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 精度报告: sdpa（Ascend 910，2026-09-16 实测）

### 1. 用例覆盖

#### kernel 层直测（36 组）

| 类别 | shape | 说明 |
|---|---|---|
| basic | B1 H4/4 S128 D64 | 基线 |
| causal | 同上 + is_causal | 下三角 |
| batch | B2 H8/8 S256 D64 | 批量 |
| tail100 / tail333 | S=100 / 333 | **非 BLOCK 整倍数**（#15a 固化） |
| vit-d80 | S197 D80 | D 非 2 幂 |
| gqa / gqa-boolmask | H8/2 S256 | GQA 广播 + mask 组合 |
| floatmask | S128 | 加性 mask |
| d128 | B2 S512 D128 | 大 head_dim |
| decode-sq1 | S1/7 | decode 形态 |

dtype: fp32 / fp16 / bf16。哨兵: 确定性 + 输入敏感（抓静默 no-op 类）。

#### 黄金（265 组，CPU fp32 生成）

basic（2B×4H×S128×D64 × 3 dtype × causal/mask 组合 × 2 seed）·
tail（S100/197/333 × D64/80 × GQA）· extreme（scale=8 + zeros/large
行，fp32-only）。生成时**双向互验**（参考 vs CPU 官方实现，分歧即报错）。

### 2. 结果

| dtype | 自研 max err | 原生（对照） | 判定 |
|---|---|---|---|
| fp32 | 1.2e-7 | ~1e-7 | ✓✓ |
| fp16 | 9.8e-4 | ~4e-4 | ✓ |
| bf16 | 3.9e-3 | ~3.9e-3 | ✓ |

黄金 265/265 PASS（自研与原生双双全过，worst 见测试报告§3）。

### 3. 关键精度决策（均有实测依据）

| 决策 | 依据 |
|---|---|
| fp32 dot 用 `input_precision="ieee"` | 默认 tf32（10-bit 尾数）在 extreme 实测 3.381e-4 超容差；ieee 后通过 |
| extreme case 用相对容差 5e-3 | softmax 饱和下 fp32 累加顺序差异 ~3e-4 属正常——**原生实现与黄金同为 3.381e-4**，自研 vs 原生仅 3.8e-6（互咬合） |
| extreme 不配 fp16/bf16 | 输入量化翻转饱和 softmax argmax 是 dtype 固有性质（实测原生同误差 1.39e-1），非实现缺陷 |
| 全遮蔽行输出 NaN | 与 aten softmax(-inf 行)=nan 语义对齐（参考与 kernel 同路） |
| 测试输入 CPU 生成后搬 NPU | flag_gems enable 接管 rand 族且其 kernel 有 UB 溢出已知缺陷，避免生成路径污染被测结论 |

### 4. 失败分析（历史，均已闭环）

| 现象 | 根因 | 处置 |
|---|---|---|
| bool mask 组 err 4.8e-2 | **参考写错**: bool→float 把遮蔽语义变加性 | 参考修正后全过（kernel 无错） |
| extreme fp32 FAIL 3.4e-4 | tf32 dot 默认精度 | ieee 修复 |
| extreme fp16 FAIL 1.4e-1 | dtype 固有（原生同值） | case 改 fp32-only |
| 黄金互验断言三连报 | fp16 量化/fp32 累加序/饱和放大 | 阈值按 dtype 分档 + extreme 相对阈值 |

### 5. 复现

```bash
python3 test/kernel_level.py                                  # 36+哨兵
python3 script/gen_golden.py                                  # 265 组 CPU
python3 script/check_accuracy.py --impl reference --device cpu # 265/265
python3 script/check_accuracy.py --impl triton  --device npu:0 # 265/265
python3 script/check_accuracy.py --impl native  --device npu:0 # 原生对照
python3 test/op_level.py                                      # 拦截+梯度
```

</details>
