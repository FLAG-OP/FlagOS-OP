# linear · thead-ppu · 开发

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 native 委托（AutogradCUDA + CUDA redispatch）。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 实测覆盖fp32 / fp16 / bf16；本记录仅为thead-ppu开发栈（[来源](../../test-report.md#original-report)，定位 2026-11-25/26 卡6真武部分 / 覆盖明细 / dtype）
- **shape / 布局** 测试覆盖5000/5120/4097/1023/3072尾块尺寸及单行、空等边界用例；支持或报错语义按测试记录（[来源](../../test-report.md#original-report)，定位 2026-11-25/26 卡6真武部分 / 覆盖明细 / shape）
- **注册与分发** AutogradCUDA；op层命中6次，inference_mode命中0，本C1记录不借用C2基键路径（[来源](../../test-report.md#original-report)，定位 2026-11-25/26 卡6真武部分 / op层拦截证据）
- **前向 / 反向** 前向及组合反向通过；PPU (2,4) 与一维 weight(4,) 对照 CPU autograd，输入/权重梯度最大误差2.9802e-8（[来源](../../test-report.md#original-report)，定位 2026-11-25/26 卡6真武部分 / 覆盖明细 / 2026-11-27反向复审）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实验记录与说明

本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。
