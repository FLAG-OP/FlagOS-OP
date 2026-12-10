# efficient_attention（aten::_efficient_attention_forward 六返回值）

六返回值主入口（output / logsumexp / philox_seed / philox_offset /
max_seqlen_batch_q / max_seqlen_batch_k）在 Ascend 910 的 A1 适配：
双键注册（AutogradPrivateUse1 + PrivateUse1），实现为稠密 BSHD 输入
经 FlagGems 四返回值入口组装（不依赖 flag_gems.enable()）。

```bash
cd ops/efficient_attention
python3 test/kernel_level.py ascend910       # 六返回值契约 + fp64 判卷 + 反向
python3 test/op_level.py ascend910           # 双键三口径拦截 + 调度路径
python3 test/framework_level.py ascend910    # mini attention consumer
python3 ../../probes/ascend910_attention_probe.py   # 含 a1_registered 项
```

范围（如实登记）: 稠密 BSHD、dropout_p=0、custom_mask_type 0/1（SQ==SK
时 1/2 等价）、scale 参数生效；packed/varlen、seqlen_k、window、dropout>0、
SQ≠SK bottom-right 显式 `NotImplementedError`。
