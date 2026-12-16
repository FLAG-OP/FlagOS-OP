# _local_scalar_dense · 交付总结

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>torch；item 底层私有原语，P800 直接复用。 | [cambricon](reports/cambricon/cambricon/README.md)<br>A1 · torch | — | — |
| dtype | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前kernel定义fp32/fp16/bf16/int32/int64/bool；仅说明代码范围，P800历史复验未归档逐dtype原始值 | [cambricon](reports/cambricon/cambricon/development.md)<br>测试定义为fp32/fp16/bf16/int32/int64/bool共6 dtype；检查host值与Python类型 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>单元素标量()与(1,)，另含多元素报错；这是当前kernel测试定义，历史P800复验只记PASS | [cambricon](reports/cambricon/cambricon/development.md)<br>测试定义覆盖0维与shape=(1,)单元素张量，shape=(4,)应报错；host标量输出无tensor布局 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>AutogradCUDA（兼容 CUDA；profile dispatch_key=CUDA） | [cambricon](reports/cambricon/cambricon/development.md)<br>AutogradPrivateUse1（兼容 PrivateUse1） | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>契约返回host Scalar，无Tensor输出反向图；不适用梯度对拍，不能据此声明其他算子反向通过 | [cambricon](reports/cambricon/cambricon/development.md)<br>契约返回host标量，不建立张量反向边，梯度数值对照不适用 | — | — |
| Kernel | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS（12 项） | — | — |
| Op | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；拦截 1 次 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>aten::_local_scalar_dense@PrivateUse1（拦截 1 次） | — | — |
| Framework | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS（等价 torch API 子进程） | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS | — | — |
| 黄金 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>36/36，0 fail | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>36/36 | — | — |
| 精度 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>判定：标量值相等 + Python 类型 + 多元素报错。覆盖：6 dtype × {0-dim, 1 元素} + 多元素报错。 | — | — |
| 性能 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops._local_scalar_dense.reference=0.0146 ms（2026-10-26T03:25:36.917559+0… | [cambricon](reports/cambricon/cambricon/performance.md)<br>历史基线；ops._local_scalar_dense.reference=0.00663 ms（2026-09-23T04:12:33.931693+… | — | — |
| 端到端 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。PASS（等价 torch API 子进程） | [cambricon](reports/cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS | — | — |
| 证据等级 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [cambricon](reports/cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](reports/cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [cambricon](reports/cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 算子总体报告: _local_scalar_dense

| 项 | 值 |
|---|---|
| 算子名称 | `_local_scalar_dense`（host 标量类） |
| 语义 | [reference.py](reference.py)：item 的底层原语：单元素稠密张量 → host 标量 |
| 硬件平台 | **2 个**：Cambricon MLU590（profile `cambricon`，torch_mlu；A1 canonical `AutogradPrivateUse1`，兼容 `PrivateUse1`）· p800-kunlunxin（P800 / XMLIR；A1 canonical `AutogradCUDA`，兼容 `CUDA`） |
| 目标设备 / 路线 | `cambricon`（MLU590-M9）/ `p800-kunlunxin`（P800）/ **A1** |
| 日期 / 状态 | 2026-09-18 定稿 / 2026-10-12 注册契约同步 / 2026-10-22 P800 交付 / 2026-10-26 复验 |

### p800-kunlunxin 接入（2026-10-22 交付 / 2026-10-26 复验）

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | torch |
| 三层验证 | `python3 example.py p800-kunlunxin` 全绿；op 层拦截 1 次 |
| 黄金 | 36/36，0 fail |
| 性能门禁 | 空闲 P800 两轮复测：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0） |

| 性能用例 | 延迟 (ms) |
|---|---:|
| reference | 0.015 |
| torch | 0.016 |

**P800 绑定结论**：reference 0.0146 ms / torch 0.0162 ms；item 底层同步路径。

### 实现矩阵（三级）

| 开发级别 | 文件 | 状态 |
|---|---|---|
| torch 级 | [kernel/torch_level.py](kernel/torch_level.py) | ✅ |
| Triton 级 | — | ⬜ 不适用（无设备码） |
| 硬件级 | — | ⬜ 不适用 |

### 验证矩阵（三层）

| 层级 | 入口 | 结果 |
|---|---|---|
| 一键三层 | `python3 example.py cambricon` | ✅ |
| kernel 层 | `test/kernel_level.py` | ✅ 12 项 |
| 框架层 | `test/op_level.py` | ✅ aten::_local_scalar_dense@PrivateUse1（拦截 1 次） |
| 应用层 | `test/framework_level.py` | ✅ |
| 黄金 | `script/` | ✅ 36/36 |
| 性能 | 采样 | ✅ 0.0965ms |

### 2026-10-12 注册契约同步

- `register_a1` 支持 `counter["n"]` 拦截计数与显式 `platform`。
- canonical key 为 `AutogradPrivateUse1`，`PrivateUse1` 作为旧 profile /
  单算子脚本态兼容 key。
- `_local_scalar_dense` 的实现导入为包态优先、脚本态 fallback，包入口使用
  `from ops._local_scalar_dense import register_a1`。
- PR #25 聚合复验覆盖 MLU 基础算子契约与代表性真实 vLLM A1 注入；本算子目录的应用层仍是等价 torch API，不能据此宣称本算子已由真实 vLLM 单独消费。

### 结论

适用层验证通过（C1 等价 torch API）；标量值相等 + Python 类型 + 多元素报错。无 Triton/硬件级（该类算子固有）。

### 交付物

[reports/development.md](reports/development.md) · [reports/test-report.md](reports/test-report.md) ·
[reports/accuracy.md](reports/accuracy.md) · [reports/performance.md](reports/performance.md)

</details>
