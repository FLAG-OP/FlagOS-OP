# gelu · thead-ppu · 开发

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 Triton 自研（#11/#15 防护 + geluFIX 写法规约）。

证据等级 **C1**，审阅状态 **未声明**。

- **dtype** 性能记录覆盖 bfloat16, float16, float32（[来源](../../perf_gelu_thead-ppu.json)）
- **shape / 布局** 测试含 5000、5120、4097 等尾块维度和空输入，另有 4096、8192 方阵性能样本（[来源](test-report.md)，定位 手写记录中的覆盖范围和性能原件）
- **注册与分发** aten::gelu 注册 AutogradCUDA，Op 拦截 9 次，inference_mode 命中 0 次（[来源](../../test-report.md#original-report)，定位 平头哥范围矩阵与 Op 层拦截证据）
- **前向 / 反向** none 与 tanh 前向及解析反向，含负尾回放与可表示区梯度检查（[来源](../../accuracy.md#original-report)，定位 FlagFix 负尾重放及置零突变回归）

[返回环境首页](README.md) · [查阅历史开发材料](../../development.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 实现与分发

[参考函数](../../../reference.py)定义 `approximate="none"` 和 `"tanh"`。前向与解析反向位于 [Triton 实现](../../../kernel/triton_level.py)，[注册入口](../../../register.py)绑定 A1 路径。

| 执行条件 | 本环境的行为 | 核对位置 |
|---|---|---|
| 常规 Autograd 注册 | `aten::gelu@AutogradCUDA`，提供反向节点 | [开发原文](../../development.md#original-report) |
| `inference_mode` | 该键历史命中为 0，不能据此声称推理加速 | [测试原文](../../test-report.md#original-report) |
| 默认生产路由 | 连续半精度大张量达到 8192² 元素时使用 Triton，其余形状按实现回退 | [路由说明](../../../REPORT.md#original-report) |

基键注入和默认生产路由的选型不同。基键下同键 redispatch 会重入，不能把本环境的回退结论直接套用到安装包。
