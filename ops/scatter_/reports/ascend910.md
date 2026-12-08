# scatter_ — 昇腾 910 平台增量

后台：`kernel/ascend910.py`，承载自 **PR #63**（head `762d0f482f5128640ed3184b069aa761d5f7903d`）。

## 归位方式

- 公共包入口、`reference.py`、`validation.py`、黄金规格、`example.py` 与 P800/真武共用一份；
- `register_a1(platform="ascend910")` 选择本后端，在 `AutogradPrivateUse1` 与
  `PrivateUse1` 成对注册 `scatter_.src` / `scatter_.value`；设备探测走 `torch_npu`；
- `fp64` 走原生 redispatch（BiShengHIR 不支持 64-bit float），这是该后端的既有行为；
- 本文件只记录昇腾增量，不重复公共实现。

## 证据来源

昇腾的直调/注册/黄金/真实 vLLM C2 证据以 **PR #63** 的原始报告为准，本 PR 未在 Ascend
硬件上复跑，不把它写成在真武环境的验证。合入后昇腾复审请以 #63 的报告和本次公共入口为准。

## 复跑命令（Ascend 环境）

```bash
python3 ops/scatter_/example.py ascend910
python3 ops/scatter_/script/check_accuracy.py --impl triton --device ascend910
```
