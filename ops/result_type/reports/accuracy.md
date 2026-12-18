# result_type · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>torch（不注册）；P800 无 fp64，float64 黄金用例按设备能力 skip（7 pass / 0 fail / 1 skip）。 | [cambricon](cambricon/cambricon/README.md)<br>experimental · torch | — | — |
| 黄金 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>7/7（1 skip），0 fail | [cambricon](cambricon/cambricon/accuracy.md)<br>8/8 | — | — |
| 精度 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](cambricon/cambricon/accuracy.md)<br>判定：公共 dtype 相等。覆盖：8 dtype × 8 dtype 提升矩阵。 | — | — |
| 端到端 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>P800历史复验应用层等价torch API子进程PASS；按设计不注册，属直接应用消费，不声明A1注入命中或真实引擎 | [cambricon](cambricon/cambricon/e2e.md)<br>当前交付停在C0；framework脚本只有原生前向，未归因消费仓库目标实现，无基线/实现对拍，不能形成C1 | — | — |
| 证据等级 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C0 | [cambricon](cambricon/cambricon/e2e.md)<br>C0 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未列入候选包 | [cambricon](cambricon/cambricon/README.md)<br>未列入候选包 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 精度分册: result_type

### 判定口径

公共 dtype 相等。参考实现 [reference.py](../reference.py) 为原生
`torch.result_type` / `self.result_type()`。

### 黄金数据

规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，共 **8** 组。

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl torch     --device mlu
```

### 结果

| 实现 | 通过 | 判定 |
|---|---|---|
| reference（CPU） | 8/8 | 公共 dtype 相等 |
| torch 级（MLU） | 8/8 | 一致 |

### P800（p800-kunlunxin）复验（2026-10-26）

```bash
python3 script/check_accuracy.py --impl torch --device cuda:1
```

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| torch | 7/7（1 skip） | 0 |

结论：P800 全用例 0 fail；P800 无 fp64，float64 用例按设备能力 skip。

</details>
