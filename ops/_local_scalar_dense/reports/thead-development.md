# _local_scalar_dense 真武开发分册

阻塞 CPU 拷贝后调用 CPU aten::_local_scalar_dense；本栈非空多元素返回首元素，区别于 item；空张量按原生报错。

参考：当前基线 ops/_local_scalar_dense/kernel/torch_level.py、register.py；PR42 head 09a8a4af7e1f8410f24d170d9621bf20bd193744，merge 59f5fdf202b293b456e5d3ea50fd90e146faabf2；PR34 head 967570c84a58182692bac0f17a2ab49530583c6a 的注册/测试差异。

详细范围、命令和限制见 [真武报告](thead-ppu.md)。
