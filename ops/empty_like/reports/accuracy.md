# empty_like · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>torch；stride 由 meta 推导，设备无关；P800 直接复用。 | [cambricon](cambricon/cambricon/README.md)<br>A1 · torch | — | — |
| 黄金 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>168/168，0 fail | [cambricon](cambricon/cambricon/accuracy.md)<br>168/168 | — | — |
| 精度 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](cambricon/cambricon/accuracy.md)<br>形状与设备继承、类型覆盖、三种内存格式、独立存储和零元素检查通过。 | — | — |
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

## 精度分册: empty_like

### 判定口径

`empty_like` 返回**未初始化**内存，无数值语义，故不做数值判定、无哨兵。
黄金约束**元数据**：(shape, dtype, stride)。参考实现
[reference.py](../reference.py) 为原生 `torch.empty_like`。

### 黄金数据

规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，共 **168** 组
（4 shape × 3 dtype × {preserve, contiguous} × {contig, transpose} × 3 seed，
另 channels_last 组）。存 self 与参考元数据，不含数值。

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl torch     --device mlu
```

### 结果

| 实现 | 通过 | 判定 |
|---|---|---|
| reference（CPU） | 168/168 | 元数据 |
| torch 级（MLU） | 168/168 | shape/dtype/stride 一致 |

### 结构性检查（kernel 层）

- preserve_format: stride == self.stride()（contig 与 transpose）。
- contiguous_format: 输出连续；channels_last: 与原生一致。
- 存储独立: `out.data_ptr() != self.data_ptr()`。
- 零元素 shape 保持。

### P800（p800-kunlunxin）复验（2026-10-26）

```bash
python3 script/check_accuracy.py --impl torch --device cuda:1
```

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| torch | 168/168 | 0 |

结论：P800 全用例 0 fail，黄金回归通过。

</details>
