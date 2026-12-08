# aten.scatter_ — 多平台统一交付

项目分组：多精度与训练算子。覆盖无归约 `aten.scatter_.src` 与 `aten.scatter_.value`。
本目录是 #62（P800）、#63（昇腾）、#76（真武）的统一公共包：公共入口只保留一份，
平台内核按文件分开。

## 接口与范围

`register_a1(dispatch_key=None, counter=None, impl="triton", platform=None)` 选择平台后端。
未指定平台时按运行时探测。选择某平台只加载该平台内核与运行时。

支持 Tensor 源与标量源、负 dim、任意 rank、合法非连续 stride、storage offset、
零维与空 index；dtype 覆盖 bool、uint8、int8/16/32/64、fp16/bf16/fp32/fp64
（昇腾 fp64 走原生）。重复 Tensor 源索引的胜者不保证；测试按允许集合判断。
重叠目标、别名、复杂量化 dtype、lazy 视图与确定性模式明确拒绝。
`reduce` / `value_reduce` 不接管，保留原生。

## 平台

| 平台 | 内核 | 注册键 | 证据 |
|---|---|---|---|
| 真武 810E | `kernel/thead_ppu.py` | `CUDA` | `reports/thead-ppu.md`，C2 `reports/c2-thead-ppu.json` |
| 昆仑芯 P800 | `kernel/p800_kunlunxin.py` | `CUDA` | `reports/p800-kunlunxin.md`（PR #62） |
| 昇腾 910 | `kernel/ascend910.py` | `AutogradPrivateUse1` | `reports/ascend910.md`（PR #63） |

真武重采将 `src`/`value` 分别计数：真实模型仅命中 `scatter_.src`（136 次，`value` 0）。

## 运行

```bash
python3 ops/scatter_/example.py thead-ppu-sail161
python3 ops/scatter_/test/threeway.py
python3 -m pytest tests/unit/test_scatter_platform_select.py -q
python3 ops/scatter_/script/check_accuracy.py --impl triton --device thead-ppu-sail161
```

性能无预设加速承诺；真武当前慢于原生与 FlagGems，见 `reports/thead-performance.md`。
本目录的应用证据范围为族级 C2 与 overload 归因，不把某平台结果外推到另一平台。
