# copy_ · 交付总结

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>Triton；dst=bf16 且 src 非 bf16 时先用原生 type_as 转换；P800 原生 copy_ 广播路径实测错值，referenc… | [cambricon](reports/cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| dtype | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>P800复验记录dst=bf16且src非bf16时先用原生type_as；当前测试三dtype源/目标组合不等于逐case实测原件 | [cambricon](reports/cambricon/cambricon/development.md)<br>历史测试表列出 fp32, fp16, bf16；具体方向、布局和容差见定位章节，不外推所有输入 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前测试定义(64,1024)、(1,14336)、(8,5000)、(7,4097)与广播；P800原生广播错值，历史复验使用物化广播源的reference | [cambricon](reports/cambricon/cambricon/development.md)<br>历史报告覆盖同形、广播、非连续src/dst与自拷贝；返回dst且cast至dst.dtype | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>AutogradCUDA（兼容 CUDA；profile dispatch_key=CUDA） | [cambricon](reports/cambricon/cambricon/development.md)<br>AutogradPrivateUse1（兼容 PrivateUse1） | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/development.md)<br>暂无独立摘要 | — | — |
| Kernel | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Op | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；拦截 4 次 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Framework | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS（等价 torch API 子进程） | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS | — | — |
| 黄金 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>78/78，0 fail | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>78/78 | — | — |
| 精度 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>同形、类型转换与广播最大误差为 0，78 组黄金通过。非连续输入、自拷贝和 int32 回退符合预期。 | — | — |
| 性能 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.copy_.reference=0.244589 ms（2026-10-26T03:23:10.693742+00:00）；ops.co… | [cambricon](reports/cambricon/cambricon/performance.md)<br>历史基线；ops.copy_.reference=0.2357 ms（2026-09-23T04:05:27.912180+00:00）；ops.copy… | — | — |
| 端到端 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。PASS（等价 torch API 子进程） | [cambricon](reports/cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS | — | — |
| 证据等级 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [cambricon](reports/cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](reports/cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未列入候选包 | [cambricon](reports/cambricon/cambricon/README.md)<br>未列入候选包 | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 算子总体报告: copy_

| 项 | 值 |
|---|---|
| 算子名称 | `copy_` |
| 语义 | [reference.py](reference.py)（原生 `dst.copy_(src)`，原地，位级标准） |
| 硬件平台 | **2 个**：Cambricon MLU590（profile `cambricon`，torch_mlu；A1 canonical `AutogradPrivateUse1`，兼容 `PrivateUse1`）· p800-kunlunxin（P800 / XMLIR；A1 canonical `AutogradCUDA`，兼容 `CUDA`） |
| 目标设备 / 路线 | `cambricon`（MLU590-M9）/ `p800-kunlunxin`（P800）/ **A1** |
| 日期 / 状态 | 2026-09-18 定稿 / 2026-10-12 注册契约同步 / 2026-10-22 P800 交付 / 2026-10-26 复验 |

### p800-kunlunxin 接入（2026-10-22 交付 / 2026-10-26 复验）

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | Triton（P800 dst=bf16 且 src 非 bf16 时先原生 type_as 转换） |
| 三层验证 | `python3 example.py p800-kunlunxin` 全绿；op 层拦截 4 次 |
| 黄金 | 78/78，0 fail |
| 性能门禁 | 空闲 P800 两轮复测：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0） |

| 性能用例 | 延迟 (ms) |
|---|---:|
| reference | 0.245 |
| torch | 0.365 |
| triton | 0.482 |

**P800 绑定结论**：自研 Triton 0.482 ms / 原生 0.245 ms（约 0.51x）；bf16 写出兜底路径功能正确，性能瓶颈同 clone。

### 实现矩阵（三级）

| 开发级别 | 文件 | 状态 |
|---|---|---|
| torch 级 | [kernel/torch_level.py](kernel/torch_level.py) | ✅ |
| Triton 级 | [kernel/triton_level.py](kernel/triton_level.py) | ✅ |
| 硬件级 | [kernel/hardware_level/README.md](kernel/hardware_level/README.md) | ⬜ 置空 |

### 验证矩阵（三层）

| 层级 | 入口 | 结果 | 详细 |
|---|---|---|---|
| 一键三层 | `python3 example.py cambricon` | ✅ | — |
| kernel 层 | `test/kernel_level.py` | ✅ | [reports/accuracy.md](reports/accuracy.md) |
| 框架层 | `test/op_level.py` | ✅ | — |
| 应用层 | `test/framework_level.py` | ✅（等价 torch API） | — |
| 黄金 | `script/gen_golden.py` + `check_accuracy.py` | ✅ 78/78 | [goldendata/](goldendata/README.md) |
| 性能 | perf 门禁 | ✅ | [reports/performance.md](reports/performance.md) |

### 2026-10-12 注册契约同步

- `register_a1` 支持 `counter["n"]` 拦截计数与显式 `platform`。
- canonical key 为 `AutogradPrivateUse1`，`PrivateUse1` 作为旧 profile /
  单算子脚本态兼容 key。
- `copy_` 的实现导入为包态优先、脚本态 fallback，包入口使用
  `from ops.copy_ import register_a1`。
- PR #25 聚合复验覆盖 MLU 基础算子契约与代表性真实 vLLM A1 注入；本算子目录的应用层仍是等价 torch API，不能据此宣称本算子已由真实 vLLM 单独消费。

### 关键数字

| 指标 | 自研 Triton | 原生 |
|---|---|---|
| 精度（78 组） | **0**（位级一致） | 0 |
| 8192² fp32 原地拷贝 | 0.242 ms | **0.237 ms** |
| 原地返回 / 广播 / 哨兵 | ✅ / ✅ / ✅ | — |

### 结论与遗留

适用层验证通过（C1 等价 torch API）、黄金 78/78、原地/广播/cast 语义正确，性能与原生持平。
遗留: 高 rank 分块、真实 vLLM 应用层。注意 copy_ 全局注册侵入性强，
编排里框架层用子进程隔离。

### A1 注入排除边界（P800 4.2 C2 实测，2026-10-26）

P800 bf16 兜底路径会经 `aten::type_as` / `Tensor.to` 转换，而两者内部
重新进入已注册的 `copy_`；当 `FLAGOS_A1_OPS` 同时含 `copy_` 与 `type_as`
时会形成 `copy_ ↔ type_as/to` 无限递归。这是 4.2 栈真实 vLLM C2
复验得到的编排边界，本 PR 只记录该边界，不修改 vLLM 编排代码。

边界约定：

- 框架级 `FLAGOS_A1_OPS` 默认列表**不含** `copy_`（与 `empty`/`detach_`/
  `result_type` 同类「按设计不注入」）；
- 单算子三层、黄金和性能验证不受影响；这些路径不经真实 vLLM 编排；
- 5.0 栈本轮 C2（#39）未注入 `copy_`，未触发；
- 若未来要放开，需先在 `type_as`/`to` 侧切断对 `copy_` 的再入
  （或改注册为「已注册不拦截」），不能仅靠约定；
- 调试时若怀疑递归，用 `A1_OPS_DEBUG=1` 看 A1 dispatch 日志里
  `copy_` 是否被 `type_as/to` 间接重入。

详见 [P800 基础 aten 接入复审记录（PR #42）](https://github.com/FLAG-OP/FlagOS-OP/pull/42)。

### 交付物清单

| 交付物 | 位置 |
|---|---|
| 开发报告 | [reports/development.md](reports/development.md) |
| 测试报告 | [reports/test-report.md](reports/test-report.md) |
| 精度分册 | [reports/accuracy.md](reports/accuracy.md) |
| 性能分册 | [reports/performance.md](reports/performance.md) |

</details>
