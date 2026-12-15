# copy_ · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>Triton；dst=bf16 且 src 非 bf16 时先用原生 type_as 转换；P800 原生 copy_ 广播路径实测错值，referenc… | [cambricon](cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| 黄金 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>78/78，0 fail | [cambricon](cambricon/cambricon/accuracy.md)<br>78/78 | — | — |
| 精度 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](cambricon/cambricon/accuracy.md)<br>同形、类型转换与广播最大误差为 0，78 组黄金通过。非连续输入、自拷贝和 int32 回退符合预期。 | — | — |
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

## 精度分册: copy_

### 1. 判卷标准

参考 [reference.py](../reference.py)：原生 `dst.copy_(src)`（纯搬运）。
容差按 **dst dtype**: fp32 1e-5 / fp16,bf16 1e-2。判定含值、原地返回
（`out is dst`）、dtype。boundary 溢出到 ±inf 用 isclose（inf==inf）。

### 2. 黄金数据

- 规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，**78** 组
- 三类: `same`（同形同/异 dtype）、`cast`（异 dtype）、`broadcast`（形状不同）
- 非整倍数: 14336/5000/4097；特殊: boundary/zeros/large

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl torch     --device mlu
python3 script/check_accuracy.py --impl triton    --device mlu
```

### 3. 结果

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| reference | 78/78 | 0 |
| torch 级 | 78/78 | 0 |
| Triton 级 | 78/78 | 0 |

### 4. 结构性检查（kernel 层）

- 原地返回 `out is dst`，dtype 恒为 dst.dtype。
- 广播 `[64,128,256]<-[128,1]`、`[8,1,5000]<-[8,1,1]`、`[16,32]<-[1,32]` 全对。
- 非连续 dst（`[::2,1::3]`）正确。
- 自拷贝（`dst.copy_(dst)`）走回退，不崩且不变。
- 哨兵: 同输入两次一致、输入变化输出变化。

### 5. 结论

精度与结构均满足验收标准。

### P800（p800-kunlunxin）复验（2026-10-26）

```bash
python3 script/check_accuracy.py --impl triton --device cuda:1
```

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| triton | 78/78 | 0 |

结论：P800 全用例 0 fail，黄金回归通过。

</details>
