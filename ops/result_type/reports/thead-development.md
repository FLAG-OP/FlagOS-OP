# result_type 真武开发分册

原生 torch.result_type 元数据直调，返回 torch.dtype；Tensor/Tensor、Tensor/Scalar、Scalar/Tensor、Scalar/Scalar，无数据转换。ATen raw schema返回整数枚举是另一层接口。

参考：当前基线 ops/result_type/kernel/torch_level.py、register.py；PR42 head 09a8a4af7e1f8410f24d170d9621bf20bd193744，merge 59f5fdf202b293b456e5d3ea50fd90e146faabf2；PR34 head 967570c84a58182692bac0f17a2ab49530583c6a 的注册/测试差异。

详细范围、命令和限制见 [真武报告](thead-ppu.md)。
