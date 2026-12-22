# 精度报告: &lt;算子名&gt;

> 在算子目录运行 `python3 script/check_accuracy.py --impl torch --device cpu` 可校验样板的 torch 实现。
> 真机对拍时选择目标实现并传入 PyTorch 设备串，记录所用 profile、命令和[黄金数据](../goldendata/README.md)。

## 1. 用例覆盖

| case | shape(s) | dtype | 分布 | special | 组数 |
|---|---|---|---|---|---|
| | | | | | |

## 2. 结果

| 实现 | 最差 abs | 最差 rel | 判定 | 触发容差的 case |
|---|---|---|---|---|
| 自研 | | | | |
| FlagGems | | | | |
| 原生 | | | | |

## 3. 失败分析（如有）

| case | 现象 | 定位过程 | 根因 | 关联 known-issue |
|---|---|---|---|---|
