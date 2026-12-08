# empty_strided 真武开发分册

torch.empty 分配底层 storage + as_strided + detach去掉view身份（无数据复制）；meta 做尺寸检查；零元素保留指定 stride；负 stride 拒绝。

参考：当前基线 ops/empty_strided/kernel/torch_level.py、register.py；PR42 head 09a8a4af7e1f8410f24d170d9621bf20bd193744，merge 59f5fdf202b293b456e5d3ea50fd90e146faabf2；PR34 head 967570c84a58182692bac0f17a2ab49530583c6a 的注册/测试差异。

详细范围、命令和限制见 [真武报告](thead-ppu.md)。
