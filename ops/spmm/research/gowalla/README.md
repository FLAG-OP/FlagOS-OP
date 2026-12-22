# SpMM 小型训练步与 Gowalla 接入预演

## 当前算子验收入口

从本目录运行下列命令。输入按固定种子生成，需目标 PPU 栈。

```bash
CUDA_VISIBLE_DEVICES=14 python3 minimal_train_closure.py --device cuda:0 --steps 20 --warmup 3 --seed 20261201
```

基线使用 CSR index_add 参考，注入组通过注册入口执行 SpMM。
两组复制同一份初始权重并新建 Adam，比较 loss、梯度和一次参数更新量。
脚本还会测量预热后的完整训练步，并断言各阶段真实交付计数。
结果写入 [train_closure_report.json](train_closure_report.json)。

梯度反例可用 `--grad-mutate 1.0 --out /tmp/closure-identity.json`
验证正常通过，用 `--grad-mutate 1.5 --out /tmp/closure-scaled.json`
验证误差超限时返回非零。报告附采集代码 SHA、设备和实际数值。

## Gowalla 历史预演与后续集成

公开参考数据来自 gusye1234/LightGCN-PyTorch @947ca2b 的
`data/gowalla/`。预演使用 CSR `(70839,70839)`、nnz `1,620,256`，
values 为 fp32，索引从 scipy int32 转为 torch int64。

下载数据到本目录后，分别运行 `gowalla_rehearsal.py run --mode native`、
`run --mode coo`、`run --mode injected`，再运行
`gowalla_rehearsal.py compare --dtype fp32`。详细命令和数据校验值见
[集成清单](../../reports/gowalla-c2-runbook.md) 和
[全图比较](rehearsal_comparison_fp32.json)。

早期 `rehearsal_{native,coo,injected}_fp32.json` 仅保存输出片段。
全图比较脚本保存完整输出到本地 `results/` 后计算误差标量。
Torch-FL/FlagScale 的真实模型训练由后续消费方提供入口和配置后开展。
