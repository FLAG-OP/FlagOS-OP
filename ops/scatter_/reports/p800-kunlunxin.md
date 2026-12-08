# scatter_ — 昆仑芯 P800 平台增量

后台：`kernel/p800_kunlunxin.py`，承载自 **PR #62**（head `ffb04d32fd4266085dc5ed42a5ddce1d97d80424`）。

## 归位方式

- 公共包入口、`reference.py`、`validation.py`、黄金规格、`example.py` 与真武/昇腾共用一份；
- `register_a1(platform="p800-kunlunxin")` 选择本后端，在 `CUDA` backend key 注册
  `scatter_.src` / `scatter_.value`；设备探测走 `torch_xmlir + torch.cuda.is_available()`；
- 本文件只记录 P800 增量，不重复公共实现。

## 证据来源

P800 的直调/注册/黄金/性能/C2 证据以 **PR #62** 的原始报告为准，本 PR 未在 P800 硬件上复跑，
不把它写成在真武环境的验证。合入后 P800 复审请以 #62 的报告和本次公共入口为准。

## 复跑命令（P800 环境）

```bash
python3 ops/scatter_/example.py p800-kunlunxin
python3 ops/scatter_/script/check_accuracy.py --impl triton --device p800-kunlunxin
```
