# native_layer_norm · p800-kunlunxin-gems5 · 开发

<!-- profile-report:begin -->
适用范围为 `p800-kunlunxin-gems5`，实现方式为 P800 native 委托与组合实现。

证据等级 **C1**，审阅状态 **PASS**。

- **dtype** FP16、BF16、FP32。来源日志使用 p800-kunlunxin 别名，环境锁对应 p800-kunlunxin-gems5。（[来源](../../test-report.md#original-report)，定位 P800（PR #68））
- **shape / 布局** 覆盖范围限已归档三层样例和黄金数据；维度、布局及边界见 P800 报告。（[来源](../../test-report.md#original-report)，定位 P800（PR #68））
- **注册与分发** 源码样例使用 AutogradCUDA，实际拦截见日志；安装候选的注册与命中另由 #88 真机验证。（[来源](../../test-report.md#original-report)，定位 P800（PR #68））
- **前向 / 反向** 适用梯度和输出最大差异见 framework 原始记录；证据仅覆盖记录中的样例。（[来源](../../example_p800-kunlunxin.log)，定位 P800（PR #68））

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
