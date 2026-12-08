# 实测发现与修正记录

以下是开发过程中的失败，均有针对性修正与后续复验；不把初始失败记录写成初次即通过。

| 发现 | 原因与修改 | 验证 |
|---|---|---|
| 空 empty_strided 丢失用户 stride | 原 zero-numel 分支走连续 empty；统一按 storage 分配再设 stride | 零元素显式 stride 的原生/direct/A1对照 |
| 负 stride 被 meta 静默规范化 | meta 路径与设备错误行为不同；明确拒绝负 stride | 非法参数原生/direct/A1对照 |
| empty_strided direct 保留 view 身份 | as_strided返回view；detach保留storage且去掉view身份，无数据复制 | `_is_view()` 对照；组合消费与黄金复验 |
| detach direct 未共享版本计数 | 直接Composite redispatch绕过ADInplaceOrView；直调改走原生detach，仅backend入口redispatch | 修改别名后x/y版本同时+1，反向和forward AD对照 |
| _local_scalar_dense 多元素测试误判 | 该低层原语在当前原生栈提取首元素，item才要求单元素；实现及reference改用低层ATen原语 | 0/1/2元素、返回Python类型、storage offset、非默认stream对照 |
| empty_like 临时meta推导修改损坏退化维stride | 新方案在(1,14336)转置丢失原stride；恢复仓库已有self.to(meta)策略 | 多dtype布局矩阵及channels_last/3d显式覆盖 |
| scatter A1拒绝带梯度src | 参考validation是direct推理检查；backend内部在no_grad下执行，上层原生autograd仍维护梯度 | src反向为1、leaf原地禁止、版本只增1；三种seed三进程对照 |
| result_type测试比较了不同API层 | raw aten返回ScalarType整数，公共torch API返回torch.dtype | 对照改为torch.result_type；代码不做多余数据转换 |
| 单元测试catalog失败 | scatter目录尚未登记及profile快照断言尚未更新 | 登记后261 pass / 1 skip / 0 fail |
| FlagGems导入缺sqlalchemy | 专用容器内补2.0.44，保持厂商torch/triton版本 | 导入通过，scatter27组三方精确对照 |

本任务使用固定基线源代码和PR快照。网络下载/环境配置记录在工作区上级；
算子验收只依据本仓库内的最终源码、测试、环境锁和实际结果。
