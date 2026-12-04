# detach 真武开发分册

直调保留原生detach包装以共享storage和版本计数；仅CUDA backend入口使用CompositeExplicitAutograd redispatch避免递归。不clone；上层原生autograd/ADInplaceOrView维护版本共享。

参考：当前基线 ops/detach/kernel/torch_level.py、register.py；PR42 head 09a8a4af7e1f8410f24d170d9621bf20bd193744，merge 59f5fdf202b293b456e5d3ea50fd90e146faabf2；PR34 head 967570c84a58182692bac0f17a2ab49530583c6a 的注册/测试差异。

详细范围、命令和限制见 [真武报告](thead-ppu.md)。
