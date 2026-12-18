# contiguous · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>Triton；转置路径在 P800 较慢（约 60.2 ms / 8.9 GB/s），正确性无损；后续可针对 XMLIR 重调 2D swizzle。 | [cambricon](cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| 黄金 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>114/114，0 fail | [cambricon](cambricon/cambricon/accuracy.md)<br>114/114 | — | — |
| 精度 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](cambricon/cambricon/accuracy.md)<br>三种浮点类型的最大误差均为 0，114 组黄金通过。连续输入返回自身，非连续视图分配新存储。 | — | — |
| 端到端 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>P800 4.2 真实 vLLM 基线/注入双跑 2026-10-26，输出 token 逐位一致（框架级 README §P800） | [cambricon](cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS | — | — |
| 证据等级 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C2 | [cambricon](cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [cambricon](cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 精度分册: contiguous

### 1. 判卷标准

参考 [reference.py](../reference.py)：原生 `.contiguous(memory_format)`。
容差 fp32 1e-5 / fp16,bf16 1e-2；额外判定连续性 + 别名语义。

### 2. 黄金数据

- 规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，共 **114** 组
- 每组合两种 layout：`contig`（别名快路径）/ `view`（transpose，拷贝路径）
- 非整倍数: 14336/5000/5120/4097；特殊: zeros/large/boundary

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl torch     --device mlu
python3 script/check_accuracy.py --impl triton    --device mlu
```

### 3. 结果

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| reference | 114/114 | 0 |
| torch 级 | 114/114 | 0 |
| Triton 级 | 114/114 | 0 |

### 4. 结构性检查（kernel 层）

- 连续性: 所有拷贝路径输出 `is_contiguous() == True`。
- 别名语义: 连续输入返回 self 本身（`out is inp`）；非连续输入分配新存储。
- stride 与原生一致；转置/permute/步长/expand 全 err 0。
- 哨兵: 同输入两次一致、输入变化输出变化。

### 5. 结论

精度与结构均满足验收标准。

### P800（p800-kunlunxin）复验（2026-10-26）

```bash
python3 script/check_accuracy.py --impl triton --device cuda:1
```

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| triton | 114/114 | 0 |

结论：P800 全用例 0 fail，黄金回归通过。

</details>
