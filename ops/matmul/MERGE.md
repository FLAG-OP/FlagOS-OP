# matmul · 多平台合入

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>分形态 dot/mv/mm/bmm 组合复用厂商 GEMM（双键注册） | [thead-ppu](reports/thead/thead-ppu/README.md)<br>native 委托（分形态组合反向）<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>native 委托（分形态组合反向） | — | — | — | — |
| dtype | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>A1 对原生实测样本 2d/fp16、2d/fp32、broadcast/fp16、broadcast/fp32；覆盖范围限原件列出的配置。 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>实测覆盖fp32 / fp16 / bf16；本记录仅为thead-ppu开发栈<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | — | — | — | — |
| shape / 布局 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>测试覆盖5000/5120/4097/1023/3072尾块尺寸及单行、空等边界用例；支持或报错语义按测试记录<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | — | — | — | — |
| 注册与分发 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>AutogradPrivateUse1 + PrivateUse1 双键；grad/no_grad 经 Autograd 键，inference_mode… | [thead-ppu](reports/thead/thead-ppu/development.md)<br>AutogradCUDA；op层命中7次，inference_mode命中0，本C1记录不借用C2基键路径<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>历史 A1 使用 CUDA 设备键直调，注册成功与生成阶段命中分别核对 | — | — | — | — |
| 前向 / 反向 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/development.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/development.md)<br>前向及分形态组合反向通过；(2,3,4)@(4,)、(4,)@(2,4,5)、(3,4)@(2,4,5) 对照CPU autograd，梯度最大误差4.7…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/development.md)<br>暂无独立摘要 | — | — | — | — |
| Kernel | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>三 dtype 直调及哨兵通过，max_rel_err=0.007812<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | — | — | — | — |
| Op | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>注册/精度/反向与回退验证通过；op层拦截7次，inference_mode命中0<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>暂无独立摘要 | — | — | — | — |
| Framework | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/test-report.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 10，GPT-2 生成 0 / engine总 10。生成… | [thead-ppu](reports/thead/thead-ppu/test-report.md)<br>bf16 mini-attention（QK^T/AV）基线/注入 out_diff=0，continuation_match=True<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/test-report.md)<br>两模型的 worker 和生成阶段均为零命中，独立定向探针逐位相等 | — | — | — | — |
| 黄金 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>暂无独立摘要 | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>30/30 PASS，报告 worst=7.692e-3<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>暂无独立摘要 | — | — | — | — |
| 精度 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/accuracy.md)<br>2d/fp16 max_abs=0.00000、rel=0.00000；2d/fp32 max_abs=0.00000、rel=0.00000；broad… | [thead-ppu](reports/thead/thead-ppu/accuracy.md)<br>30/30 PASS，报告 worst=7.692e-3；黄金实测记录，容差规则见精度分册，未将阈值作为误差<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/accuracy.md)<br>tiny-Llama 与 tiny-GPT-2 的基线、注入 token 序列分别一致，不能据此推断该算子的局部误差 | — | — | — | — |
| 性能 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/performance.md)<br>2d/fp16 A1 0.0658 / native 0.0653 ms；2d/fp32 A1 0.2109 / native 0.2101 ms；bro… | [thead-ppu](reports/thead/thead-ppu/performance.md)<br>fp16 M=K=N=4096，native_impl 1.0394ms、native_direct 1.0391ms；warmup20/iters100…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/performance.md)<br>模型级基线 / 注入用时（秒）为 tiny-llama 0.2717 / 0.3377，tiny-gpt2 0.2717 / 0.4448，生成阶段未消费… | — | — | — | — |
| 端到端 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>2026-12-09 双模型 token 一致；SmolLM2 生成 0 / engine总 10，GPT-2 生成 0 / engine总 10。生成… | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1最小消费者。bf16 mini-attention（QK^T/AV）基线/注入 out_diff=0，continuation_match=True；…<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>2026-12-01 复测仅确认路由边界。两模型的 worker 和生成阶段均为零命中，独立定向探针逐位相等 | — | — | — | — |
| 证据等级 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/e2e.md)<br>C2-routing-boundary | [thead-ppu](reports/thead/thead-ppu/e2e.md)<br>C1<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/e2e.md)<br>C2-routing-boundary | — | — | — | — |
| 验收 / 审阅 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>PASS | [thead-ppu](reports/thead/thead-ppu/README.md)<br>未声明<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>PASS | — | — | — | — |
| 随包发布 | [ascend910-c2-vllm](reports/ascend/ascend910-c2-vllm/README.md)<br>候选实测环境 ascend910，尚未批准 | [thead-ppu](reports/thead/thead-ppu/README.md)<br>安装候选 thead-ppu-c2 的补充证据<br><br>[thead-ppu-c2](reports/thead/thead-ppu-c2/README.md)<br>候选实测，尚未批准 | — | — | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 合并流程（MERGE）— ops/matmul 公共骨架

> 本目录为公共算子骨架, thead-ppu 首交付（issue #55）; PR #35（昆仑芯
> P800）与 PR #53（寒武纪 MLU590）在途。合入按以下七步执行, 平台范围
> 不互相推广（issue #55 明确排除项条款）。

1. **基线对齐**: 基于 main 最新 `ops/matmul`（本骨架）重建 PR 分支。
2. **平台文件合并**: `kernel/` 下按 sdpa 范式启用 `kernel/backends/`
   选择器（第二平台出现时）; 各平台 backend 保留自己的守卫与绑定文档。
3. **register 合并**: `_backend_for` 扩表 + `_probe_ok` 各平台守卫
   （xmlir → p800、torch_mlu → mlu590、PPU 栈 → thead）; key 映射按
   各自 PLATFORM.md（P800=AutogradCUDA、MLU=AutogradPrivateUse1、
   PPU=AutogradCUDA）。
4. **catalog 合并**: `ops/catalog.yaml` 的 platforms 按 family 合并,
   逐 profile 证据记录不共享（issue #41 口径）; 跑
   `python3 scripts/build_ops_index.py --check`。
5. **perf 注册合并**: `common/perf_registry.py` 的 provider 名不冲突
   （ops.matmul.<impl> 命名空间）; 形状组按平台分档。
6. **测试合并**: 三层测试的平台分段用 `platform=` 显式守卫;
   `--all` 同进程串跑不残留（钉选/env 恢复惯例）。
7. **回归验收**: 各平台 `python3 example.py <profile>` 三层全绿 +
   `build_ops_index --check` + `evidence_check` + `pytest tests/unit`。


### Ascend 910 合入记录（issue #72, 2026-12-08）

- 本平台按 **platform facade 范式**合入: `kernel/ascend910.py` +
  `kernel/platform.py`; `_BACKENDS` 扩 ascend910; 双键
  `AutogradPrivateUse1 + PrivateUse1`（grad/no_grad + inference_mode）。
- 实现: 分形态 dot/mv/mm/bmm 组合复用厂商 GEMM; 2D/3D/广播/1D 全形态
  与 `aten::matmul` 原生逐位一致（probe items.matmul_route）。
- 三层/黄金/性能全绿; C2 为 routing-boundary（引擎内定向探针逐位一致）。
- 回归: `python3 test/kernel_level.py ascend910` +
  `test/op_level.py` + `test/framework_level.py` +
  `scripts/build_ops_index.py --check` + `pytest tests/unit`。

</details>
