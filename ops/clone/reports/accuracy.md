# clone · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>Triton；bf16/fp16/fp32 同 dtype 拷贝正常；无额外兜底。 | [cambricon](cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| 黄金 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>48/48，0 fail | [cambricon](cambricon/cambricon/accuracy.md)<br>48/48 | — | — |
| 精度 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](cambricon/cambricon/accuracy.md)<br>FP32、FP16、BF16 最大误差均为 0，48 组黄金通过，存储独立且视图 stride 与原生一致。 | — | — |
| 端到端 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。PASS（等价 torch API 子进程） | [cambricon](cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS | — | — |
| 证据等级 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [cambricon](cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [cambricon](cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 精度分册: clone

### 1. 判卷标准

参考 [reference.py](../reference.py)：CPU/设备原生 `self.clone()`（纯拷贝，
位级标准）。容差按 dtype: fp32 1e-5，fp16/bf16 1e-2。

### 2. 黄金数据

- 规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，共 **48** 组
- 特殊用例: zeros / large / boundary；非整倍数: 14336/5000/5120/4097

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl torch     --device mlu
python3 script/check_accuracy.py --impl triton    --device mlu
```

### 3. 结果

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| reference | 48/48 | 0 |
| torch 级 | 48/48 | 0 |
| Triton 级 | 48/48 | 0 |

### 4. 结构性检查（kernel 层）

- shape/dtype/stride 与原生 `preserve_format` 一致（含视图）。
- 存储独立: `out.data_ptr() != src.data_ptr()`；修改 out 不影响 src。
- 哨兵: 同输入两次一致、输入变化输出变化。
- 回退: int32 等走原生，与注册前原生参考一致。

### 5. 结论

精度全部位级一致，满足验收标准。

### P800（p800-kunlunxin）复验（2026-10-26）

```bash
python3 script/check_accuracy.py --impl triton --device cuda:1
```

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| triton | 48/48 | 0 |

结论：P800 全用例 0 fail，黄金回归通过。

</details>
