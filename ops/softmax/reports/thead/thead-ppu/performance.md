# softmax · thead-ppu · 性能

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 native 委托（softmax.int 重载 + 解析反向）。

证据等级 **C1**，审阅状态 **未声明**。

- **性能** fp16 shape=[8,32,2048,2048]，native_impl 4.1583ms、native_direct 4.1583ms；warmup20/iters100，同步计时（[来源](../../perf_softmax_thead-ppu.json)，定位 rows[0]；method字段与对应性能分册测量口径）

[返回环境首页](README.md) · [查阅历史性能材料](../../performance.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
