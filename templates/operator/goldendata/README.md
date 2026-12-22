# 黄金数据目录

**入库**: 只有 `inputs_spec.yaml`（规格）。
**生成物**（`data/`、`index.json`）体积大，随用随生成，不入库:

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
```

## 规格字段（inputs_spec.yaml）

| 字段 | 含义 | 示例 |
|---|---|---|
| `shapes` | 多组维度（覆盖非 BLOCK 整倍数，防 [#15](../../../docs/known-issues.md) 类尾块坑） | `[[1,14336],[8,5000]]` |
| `dtypes` | 精度 | bf16/fp16/fp32 |
| `distribution` | 随机分布 | normal/uniform |
| `scale` | 分布幅度 | 2.0 |
| `seeds_per_case` | 每组合的随机种子数（数量维度） | 3 |
| `special` | 特殊功能用例 | 见下表 |

## special 用例

| 值 | 注入内容 | 抓什么问题 |
|---|---|---|
| `zeros` | 展平后的第 0–7 个元素置零 | 除零、0 的处理分支 |
| `large` | 第 8–15 个元素交替置为 +1e4、-1e4 | exp 溢出、精度坍塌 |
| `boundary` | 第 16–23 个元素交替置为 +max/2、-max/2 | 饱和/截断处理 |

黄金参考 = `../reference.py` 的 fp32 实现（cast 回输入 dtype），
与 `scripts/accuracy_report.py` 同口径。

`metric` 指定判定类型。`pointwise_abs` 使用 dtype 对应的绝对容差，
`relative` 使用 `max|out-ref| / max|ref|`。有限输出按所选判据校验，
NaN 与正负无穷逐项对照位置。文件名包含 shape，索引记录每份数据的哈希。

索引保存生成时的 `metric` 和 `tolerance`，因此 `--spec` 生成到其他
`--out` 目录后，可直接用 `--golden` 读取相同判据。历史索引未存这两项时，
检查脚本使用算子目录默认规格。空索引会直接报错。

特殊值按展平后的元素位置注入，保留输入 shape，元素不足时只修改存在的位置。
重复的规格输出路径会在写文件前被拒绝，历史索引引用同一文件多次也会报错。
候选输出的 shape 与 dtype 均须匹配黄金输出。
