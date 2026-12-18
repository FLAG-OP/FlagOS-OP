# dropout · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>Triton（P800 随机分支委托原生）；P800 随机分支委托原生 dropout：Triton Philox 流与 bf16 store 未通过统计… | [cambricon](cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| 黄金 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>189/189，0 fail | [cambricon](cambricon/cambricon/accuracy.md)<br>189/189 | — | — |
| 精度 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](cambricon/cambricon/accuracy.md)<br>历史确定性分支核对别名/全零/非法p；随机分支按值域、drop比例与seed统计判定，最大drop偏差0.0016，189组黄金通过 | — | — |
| 端到端 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。PASS（等价 torch API 子进程） | [cambricon](cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS | — | — |
| 证据等级 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [cambricon](cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未列入候选包 | [cambricon](cambricon/cambricon/README.md)<br>未列入候选包 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 精度分册: dropout

### 1. 判定口径（重要）

dropout 含 RNG，Triton Philox 流与 PyTorch 原生**不同**，因此分两类判定：

| 分支 | 判据 |
|---|---|
| train=False / p=0 | 位级：返回 input 本身（别名） |
| p=1 | 位级：全零 |
| 0<p<1 | 结构 + 统计：shape/dtype/stride、值域 `{0, x/(1-p)}`、drop 比例 ≈ p、非别名、seed 可控 |

容差: fp32 1e-5 / fp16,bf16 1e-2；drop 比例容差 0.02。

### 2. 黄金数据

- 规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，**189** 组
- deterministic 108 组（存 expected，位级）+ stochastic 81 组（存输入/参数）
- shape 含非整倍数 14336/5000/5120/4097

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl triton    --device mlu
```

### 3. 结果

| 实现 | 通过 | 说明 |
|---|---|---|
| reference | 189/189 | 统计自洽 |
| torch 级 | 189/189 | 原生 |
| Triton 级 | 189/189 | 最大 drop 比例偏差 0.0016 |

### 4. 统计细节

- 存活元素严格等于 `input/(1-p)`（相对误差 < 5%，bf16 含舍入）。
- 被 drop 元素严格为 0。
- drop 比例: p=0.1/0.5/0.9 在 n≥65536 下偏差 < 0.002（远小于 0.02 门限）。
- `torch.manual_seed` 控制: 同 seed 输出逐位一致；异 seed 输出不同。

### 5. 结论

确定性分支位级一致、随机分支统计合规，满足验收标准。

### P800（p800-kunlunxin）复验（2026-10-26）

```bash
python3 script/check_accuracy.py --impl triton --device cuda:1
```

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| triton | 189/189 | 0 |

结论：P800 全用例 0 fail，黄金回归通过。

</details>
