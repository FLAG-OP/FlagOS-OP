# embedding · thead-ppu · 开发

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 原生 index_select 与 embedding_backward 委托。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 已登记性能样本 float16，其他类型支持范围见独立测试（[来源](../../perf_fp16_thead-ppu.json)）
- **shape / 布局** 性能样本 num_weights=4096、num_indices=1024、dim=128；完整范围待独立登记（[来源](../../perf_fp16_thead-ppu.json)）
- **注册与分发** 开发栈算子用 AutogradCUDA，中央 CUDA 基键独立配置。历史探针前者命中 6/7，inference_mode 未命中（[来源](../../../PLATFORM.md#original-report)，定位 5. thead-ppu 绑定 / A1 拦截 key 与中央 YAML 分层）
- **前向 / 反向** 性能记录含前向 5 项及反向 2 项，非完整精度验收（[来源](../../perf_fp16_thead-ppu.json)）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
