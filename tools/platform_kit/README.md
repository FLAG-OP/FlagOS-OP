# FlagOS-OP 0.17.0rc4 平台测试交接包

本包用于 [昆仑芯 P800 双环境验收 #88](https://github.com/FLAG-OP/FlagOS-OP/issues/88)。
请优先在 P800 的 FlagGems 5.0 环境运行。4.2 使用独立环境，缺失时在工单单列阻塞。
用 [GitHub 预发布页](https://github.com/FLAG-OP/FlagOS-OP/releases/tag/v0.17.0rc4)
提供的 SHA256 核验外层压缩包。解压后进入含本文件和 `run.py` 的目录。

| 环境名 | PyTorch | FlagGems | 源码测试 | 安装报告 |
|---|---|---|---:|---:|
| p800-kunlunxin-gems5 | 2.9.0+cu129 | 5.0.0 | 27 | 9 个入口，37 项 |
| p800-kunlunxin | 2.9.0+cu129 | 4.2.1rc0 | 48 | 11 个入口，45 项 |

- 5.0 包含 embedding、sdpa_math、spmm，新增 linear、gelu、layer_norm、native_layer_norm.out、softmax.int 和 _softmax.out。
- 4.2 包含 embedding、sdpa、sdpa_math、type_as、clone、contiguous、empty_like、empty_strided、detach、item、_local_scalar_dense。
- 使用已授权的单卡，提前将其映射到逻辑 `cuda:0`。保留厂商驱动、XMLIR 和已有软件栈。框架仅报告 GPU 时需要 `xpu-smi` 确认同型号 P800 清单。
- 请用 Python 3.10+。管理和开发演练依赖 PyYAML、pytest、build、hatchling、packaging 和 torch。源码、上游、安装检查使用对应厂商栈，隔离模式无法访问仅由 PYTHONPATH 或用户 site 提供的依赖。
- `release-metadata.json` 固定源码提交、分环境计划和三份文件的 SHA256。交接包内的 qualification.zip 已包含 wheel。

## 运行

先在包根目录核对校验值，并在每个使用的 shell 中设置对应环境名和输出目录。4.2 环境将 PROFILE 改为 `p800-kunlunxin`。

```bash
sha256sum -c SHA256SUMS
PROFILE=p800-kunlunxin-gems5
RESULTS="$PWD/results/$PROFILE"
unset FLAGOS_OP_DISABLE GELU_P800_IMPL
```

核验成功后逐项运行。每个命令创建新的独立目录，失败时先保留原始记录，再做其他不受影响的检查。

```bash
python3 -I run.py manage "$PROFILE" --results "$RESULTS"
python3 -I run.py develop "$PROFILE" --results "$RESULTS"
python3 -I run.py source "$PROFILE" --results "$RESULTS"
python3 -I run.py upstream "$PROFILE" --results "$RESULTS"
```

安装检查会在所选解释器中安装和卸载本包。请单独切换到已具备对应厂商依赖、
未预装 flagos_op 的可丢弃环境，重新核对 PROFILE、RESULTS 和当前目录后执行。
不要对共享基础环境直接操作。脚本不下载依赖。

```bash
python3 -I run.py installed "$PROFILE" --disposable --results "$RESULTS"
```

## 如何判读

1. 管理检查重建 wheel 和 qualification.zip，核对 74 条来源记录，其中 64 条映射、10 条附原因排除，合计 20 种算子、6 套安装环境、53 个组合。哈希有差异时保留工具版本与差异，设备测试使用原包。
2. 开发演练检查模板、重复创建保护及草稿隔离。5.0 的 embedding 历史摘要缺少 shape，严格模式按预期报告该项。源码回归分别记录 kernel、op、framework，失败时保留全部 case 日志。
3. 上游独立探针共 10 次。即使步骤执行完成也要检查 `failed_probes`，与候选包安装结果单列。
4. 安装报告含 1 个未注入基线，每个算子分别检查 only、all、context、spawn。记录实际命中、输出、适用梯度和退出还原。5.0 另测 GELU tanh。单环境复判预期退出 1，只接受 `validated` 含本环境、`errors=[]` 且缺其余五套环境。错哈希、错环境和禁用检查需符合预期，卸载后 `cleanup=restored`。
5. 每个运行目录仅回传脱敏的 `evidence/`，包含 summary.json、原始 JSON、日志和失败诊断。正文列出版本、物理与逻辑卡映射、命令、各步退出码、首错及最小复现。不要上传凭据、内部地址或敏感路径。诊断构建和失败原件分开留档。

本轮只验证单卡小样例。安装验收与源码交付、引擎 C2、稳定版发布分开记录。
