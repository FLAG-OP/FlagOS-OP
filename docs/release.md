# FlagOS-OP 0.17.0rc1 候选包

本包用于平台安装自测，尚未公开预发布。回收并审阅实机报告后再决定公开范围。
[六平台开发总表](../ops/README.md)记录源码覆盖。本轮安装候选含 **7 个算子、5 套环境、13 个组合**，其中 0 个已获安装验收批准。

## 平台自测清单

| 平台 | 环境名 | PyTorch | FlagGems | 待测算子 |
|---|---|---|---|---|
| 真武 810E | [`thead-ppu-c2`](../configs/env/thead-ppu-c2.lock.yaml) | `2.11.0+v0.1.0.ppu2.1.0.oe` | `5.4.0+g0d95c2092` | [embedding](../ops/embedding/reports/thead/thead-ppu-c2/README.md)、[sdpa_math](../ops/sdpa_math/reports/thead/thead-ppu-c2/README.md)、[gelu](../ops/gelu/reports/thead/thead-ppu-c2/README.md)、[linear](../ops/linear/reports/thead/thead-ppu-c2/README.md)、[layer_norm](../ops/layer_norm/reports/thead/thead-ppu-c2/README.md)、[native_layer_norm](../ops/native_layer_norm/reports/thead/thead-ppu-c2/README.md) |
| 昆仑芯 P800 | [`p800-kunlunxin`](../configs/env/p800-kunlunxin.lock.yaml) | `2.9.0+cu129` | `4.2.1rc0` | [embedding](../ops/embedding/reports/kunlunxin/p800-kunlunxin/README.md)、[sdpa_math](../ops/sdpa_math/reports/kunlunxin/p800-kunlunxin/README.md) |
| 昆仑芯 P800 | [`p800-kunlunxin-gems5`](../configs/env/p800-kunlunxin-gems5.lock.yaml) | `2.9.0+cu129` | `5.0.0` | [embedding](../ops/embedding/reports/kunlunxin/p800-kunlunxin-gems5/README.md)、[sdpa_math](../ops/sdpa_math/reports/kunlunxin/p800-kunlunxin-gems5/README.md)、[spmm](../ops/spmm/reports/kunlunxin/p800-kunlunxin-gems5/README.md) |
| 寒武纪 MLU590 | [`cambricon`](../configs/env/cambricon.lock.yaml) | `2.12.1+cpu` | `5.0.2` | [embedding](../ops/embedding/reports/cambricon/cambricon/README.md) |
| 昇腾 910C | [`ascend910`](../configs/env/ascend910.lock.yaml) | `2.10.0+cpu` | `5.3.5` | [embedding](../ops/embedding/reports/ascend/ascend910/README.md) |

壁仞 166M、燧原 GCU 保留在总表，本次没有可注入的候选实现。

只有厂商、设备类型、型号以及框架版本都匹配时才接入。同一硬件上的不同环境分别回传。请在已有厂商驱动和匹配运行时的 Python 3.10+ 隔离环境中执行。设备型号以环境锁和实际探测输出为准，昇腾开发栈登记的设备名为 `910_9382`。

点击表中的算子查看对应环境的源码证据。平头哥 sdpa_math 沿用历史引擎验证的 `torch_level` 实现，昆仑芯使用 `p800_fast_level`。寒武纪 embedding 的历史报告基于 PyTorch 2.11.0+cpu 和 FlagGems 5.3.5，本轮以表中环境锁版本为准，需重新实测。昆仑芯 SpMM 的部分 Gowalla 原件与文字报告所列环境名不一致，安装验证仅采信本轮匹配环境的回传。

平头哥和昆仑芯的 embedding、sdpa_math 同时登记 CUDA 与 AutogradCUDA，两种模式分别检查命中。昇腾和寒武纪的 embedding 只登记 AutogradPrivateUse1，昆仑芯 SpMM 只登记 AutogradCUDA。这些只登记反向键的入口在 inference_mode 下保留原有设备路径。其余入口按表中指定的推理范围验证。

只有 `enable(unused=...)` 的 FlagGems 4.2 环境会获得显式列表形式的 `only_enable(include=[...])` 与 `use_gems(include=[...])` 兼容入口，该环境不支持通过兼容入口加载默认配置或 YAML 文件。

## 安装和回传

解压后进入含 wheel 的目录。安装不下载依赖。若已安装同版旧包，先卸载该包或在安装命令中加入 `--force-reinstall`。

```bash
sha256sum -c SHA256SUMS
python3 -m pip install --no-index --no-deps ./flagos_op-0.17.0rc1-py3-none-any.whl
python3 verify_installed.py --wheel ./flagos_op-0.17.0rc1-py3-none-any.whl --output result.json
```

脚本在隔离进程中自动识别当前环境。可加 `--profile <环境名>` 核对预期环境，用 `--device 0` 选择可见卡序号。仅通过 PYTHONPATH 或用户 site 安装的依赖在隔离模式下不可用。同一进程请使用同型号设备，启动前设置厂商可见卡环境变量。

无论成功还是失败，请按环境名命名并回传原始 JSON。报告包含安装路径、版本、硬件、测试输出、耗时和错误日志，回传前请检查日志中是否有环境敏感信息。失败时同时说明复现命令。无需上传权重或训练数据。

## 业务调用

安装后重启进程。原有的 `flag_gems.enable()`、`only_enable(include=[...])` 和 `use_gems()` 通过同一注册器使用候选实现。仅安装或导入 Python 不会主动调用 enable。

```python
import torch
import flag_gems

device = flag_gems.runtime.device.name
weight = torch.arange(32, device=device, dtype=torch.float32).reshape(8, 4)
ids = torch.tensor([1, 4], device=device)
with flag_gems.use_gems(include=["embedding"]):
    result = torch.nn.functional.embedding(ids, weight)
    import flagos_op
    print(result, flagos_op.status()["operators"])
```

诊断中的 `offered` 仅表示实现交给注册器，`consumed` 且 `hits > 0` 记录实际成功调用。退出上下文后状态为 `context_exited`。遇到不匹配环境请查看 `flagos_op.status()` 的 `hardware`、`versions`、`reason`。新进程可用 `FLAGOS_OP_DISABLE=1 python3 app.py` 临时禁用，用 `python3 -m pip uninstall flagos-op` 卸载后重启。避免叠加同一入口的源码手工注册。

## 算子范围

| 算子 | ATen 入口 | 本次范围 |
|---|---|---|
| `embedding` | `aten::embedding` | 整数索引、稠密查表及一阶权重梯度，含 padding 与重复索引频率缩放 |
| `sdpa_math` | `aten::_scaled_dot_product_attention_math` | 显式 MATH 入口，输出和概率及其一阶梯度，不修改 attention backend 选择 |
| `gelu` | `aten::gelu` | none 和 tanh 推理前向，连续或可连续化的浮点张量 |
| `linear` | `aten::linear` | 平头哥基键直调，推理前向 |
| `layer_norm` | `aten::layer_norm` | 平头哥基键直调，推理前向 |
| `native_layer_norm` | `aten::native_layer_norm.out` | 仅 out 重载，保留 default 原有路径 |
| `spmm` | `aten::_sparse_mm` | 仅 CSR 与同类型稠密矩阵，训练步前向和一阶梯度 |

wheel 只包含启动钩子、注册适配、运行时清单和指定实现及其依赖。开发示例、基准、黄金数据、厂商框架和完整引擎均不随 wheel 安装。C0、仅路由边界、待审阅记录及缺少兼容适配的实现保留在源码层。

## 回收与验收

在离线包目录将各环境的 JSON 放入 `reports/` 后执行。此步骤只需要 Python 标准库。

```bash
python3 check_qualification.py --wheel ./flagos_op-0.17.0rc1-py3-none-any.whl reports/*.json
```

工具检查 wheel 摘要、已安装文件、环境、原生基线、逐项启用、全量启用、上下文退出和 spawn 子进程。比较固定输入、输出形状、dtype、数值及下游 loss，浮点容差为 `atol=rtol=5e-4`。embedding 验证 padding 和重复索引的权重梯度。因部分设备缺少原生频率缩放反向，该项基线保留设备前向并使用预先计算的 CPU 参考梯度，基线耗时不能用于训练加速比。sdpa_math 同时对拍双输出与 Q、K、V 梯度，SpMM 用稠密对照校验 CSR 前向和两侧梯度。每次预热后同步采样 5 次，耗时用于诊断，不据此宣称加速。缺少环境、重复报告、零命中或输出不符都会返回非零。

通过表示该 wheel 的最小消费者自测通过。真实引擎 C2、源码合入与安装验收分别记录。审阅人仍需核对设备、命中、回退与实验边界，工具不会自动发布。

## 维护者构建

在源码根目录的独立构建环境安装 build、hatchling、PyYAML 和 CPU PyTorch。安装回归使用临时虚拟环境和模拟的 FlagGems 身份，不能替代平台实测。

```bash
python3 scripts/build_ops_index.py --check
python3 scripts/evidence_check.py
python3 scripts/build_candidate.py --check
python3 -m build --wheel --no-isolation
python3 scripts/check_wheel_install.py dist/flagos_op-0.17.0rc1-py3-none-any.whl
python3 scripts/build_candidate.py --wheel dist/flagos_op-0.17.0rc1-py3-none-any.whl
```

更新[候选配置](../configs/release/candidates.yaml)后运行 `python3 scripts/build_candidate.py` 刷新本页。构建产物位于 `dist/`。审批格式与变更规则见[维护说明](../configs/release/README.md)。
