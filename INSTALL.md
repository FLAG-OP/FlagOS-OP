# 安装与使用

候选版 [`0.17.0rc4`](https://github.com/FLAG-OP/FlagOS-OP/releases/tag/v0.17.0rc4) 仅供平台验证。先核对[候选环境和算子范围](docs/release.md)。三平台统一候选验收完成前，不将此版本视为稳定发布。
使用具备厂商驱动、PyTorch、Triton 和 FlagGems 的基础环境，建议使用专用容器或虚拟环境。
解压离线包后在该目录执行，安装不会联网或升级已有框架。

```bash
sha256sum -c SHA256SUMS
python3 -m pip install --no-index --no-deps ./flagos_op-0.17.0rc4-py3-none-any.whl
python3 verify_installed.py --wheel ./flagos_op-0.17.0rc4-py3-none-any.whl --output result.json
```

业务仍用原有入口。下例适用于清单中含 embedding 的五套环境。
寒武纪 `mlu590` 环境仅收录 SDPA，可用 `include=["scaled_dot_product_attention"]`
配合 `torch.nn.functional.scaled_dot_product_attention`。具体输入见自测脚本。

```python
import flag_gems
import torch

device = flag_gems.runtime.device.name
weight = torch.arange(32, device=device, dtype=torch.float32).reshape(8, 4)
ids = torch.tensor([1, 4], device=device)
with flag_gems.use_gems(include=["embedding"]):
    output = torch.nn.functional.embedding(ids, weight)
    import flagos_op  # 仅查看诊断信息时需要
    print(output, flagos_op.status())
```

需要进程范围全量启用时，沿用 `flag_gems.enable()`。每个进程选择一种启动方式。
修改环境后请新启进程。临时禁用用 `FLAGOS_OP_DISABLE=1 python3 app.py`，
卸载用 `python3 -m pip uninstall flagos-op`。正在运行的进程退出后才完全清除本次注册。

详见[安装与问题排查](docs/installation.md)及[源码开发指南](CONTRIBUTING.md)。
