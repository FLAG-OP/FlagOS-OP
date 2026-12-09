# Softmax 与 LayerNorm 多平台验证快照

源码取自开发提交 `15379c0`，保留算子实现、测试和独立执行入口。此快照基于原始模板提交 `04f3f68`，供审阅和复现。上游当前已有同名算子，合并前需逐项比对实现与验收接口。

| 平台 | Softmax | LayerNorm | 联合 BERT |
|---|---|---|---|
| 昆仑芯 P800 | 171 内核、21 接口、54 黄金通过 | 78 内核、54 黄金通过 | 训练、推理通过 |
| 平头哥 PPU-ZW810E | 171 内核、21 接口、54 黄金通过 | 78 内核、54 黄金通过 | 训练、推理通过 |
| 寒武纪 MLU590 | 171 内核、21 接口、54 黄金通过 | 78 内核、54 黄金通过 | 训练、推理通过 |
| 壁仞 Biren166M | 历史 Softmax 完整验证通过 | 扩展精度用例存在缺口 | 历史联合验证通过，本轮运行环境异常 |
| 昇腾 | 尚未上机验证 | 尚未上机验证 | 尚未跑通 |

前三行来自 2026-11-25 的设备日志。既有结果对应开发快照，本分支重新整理后只做了静态检查，尚未在硬件上重跑。跨平台性能与昇腾结果尚未验收。

在各自设备运行环境中，从仓库根目录执行（`DEVICE` 为 `mlu`、`cuda` 或 `supa`）：

```bash
python3 ops/softmax/example.py --device "$DEVICE"
python3 ops/layer_norm/example.py --device "$DEVICE"
python3 tests/framework_level/combined_nonlinear.py --device "$DEVICE"
```

昆仑芯和 PPU 都通过 `cuda` 兼容接口工作。仅在平头哥 PPU 环境设置 `BISHE_CUDA_BACKEND=ppu`。壁仞需要按各算子硬件目录的说明编译 SUPA 动态库。测试模型为随机初始化的小型 BERT，验证调用路径和数值一致性。
