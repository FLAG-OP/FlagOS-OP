# 真武810E 基础算子真实vLLM C2报告

日期：2026-12-04；profile：`thead-ppu-sail161`；consumer：`vllm-v1-tiny-llama`。
**5个算子（empty_strided/empty_like/item/_local_scalar_dense/scatter_）通过C2验收器，待项目审阅；detach 按评审意见 B 拆出单独跟踪、保持 C1；detach_/result_type 按项目直调边界不适用 A1 C2。**
整批状态PARTIAL，不能声称8/8 C2通过。旧周报假定完成的文字不构成验证证据。

## 环境与输入

沿用专用rootless容器及物理卡11→逻辑cuda:0；SDK1.6.1、torch2.7.0、Triton3.3.0。
真实vLLM0.10.0 V1 EngineCore，TP1，FP16，eager，max_model_len128，max_num_seqs4，
max_num_batched_tokens128，KV cache64 blocks（1024 tokens），禁prefix caching。
模型来自仓库`_aten_harness.ensure_model`：2层、hidden64、4 heads、head16、vocab24，
随机权重seed0；不宣称预训练模型质量或大模型兼容性。
六条固定非空prompt，各生成8 token；temperature0.8/top_k8/top_p0.9/seed123/ignore_eos。
显式PyTorch sampler，原生与注入路径一致。默认FlashInfer路径对per-request seed本来会回退PyTorch，
日志保留该事实；未声称FlashInfer采样路线验证。
模型SHA256见每个run的model-identity.json，源码SHA256见source-identity.json。
测试基于分支 `feat/thead-foundation-scatter` 的 C2 采集改动（模型/源码 SHA256 见各 run）。

## 实际结果

| 算子 | 初始化命中 | correctness命中 | measured命中 | 注入/原生延迟 | 结论 |
|---|---:|---:|---:|---:|---|
| empty_strided | 35 | 193 | 965 | 1.1676 | PASS / C2待审阅 |
| empty_like | 6 | 39 | 195 | 1.1676 | PASS / C2待审阅 |
| item | 0 | 51 | 255 | 1.1676 | PASS / C2待审阅 |
| scatter_ | 0 | 17 | 85 | 1.1676 | PASS / C2待审阅 |
| _local_scalar_dense | 0 | 34 | 170 | 1.0244 | PASS / C2待审阅 |
| detach | 0 | 0 | 0 | 1.0242 | B：拆出单独跟踪，保持 C1 |
| detach_ | — | — | — | — | A1 C2不适用；保持C1 |
| result_type | — | — | — | — | A1 C2不适用；保持C1 |

前四项来自同一次联合注入实验，性能比值是整组影响，不能分解为单算子耗时。
`_local_scalar_dense`单独运行：联合item替换把标量提取移到CPU，使其CUDA自然路径零命中。
通过项输出token逐位相同，prompt logprob最大绝对差0，均满足正确性/性能/归因门禁。
scatter_ 已于 2026-12-05 分别计数：真实模型仅命中 `scatter_.src`（136 次），`scatter_.value` 为 0；见 `ops/scatter_/reports/c2-thead-ppu.json`。
性能数据包含Python计数和时间戳开销（measured内不写计数文件），无扣除。

## 失败与边界（全部保留）

- `baseline-probe.log`：最初自动KV cache过大，FlexAttention触发不支持64-bit indexing；限制cache后原生通过。
- `run-all-20261204`：六算子启动注入，真实前向FakeTensor创建报raw Tensor已关联Python对象，注入退出1。
- `run-no-detach-20261204`：探索性五算子实验，4项通过但_local_scalar_dense零命中；最终证据以final开头运行替代。
- `run-lsd-head64-20261204`：head64模型单独注入_local_scalar_dense，输出一致但生成零命中，PARTIAL。
- `run-detach-head64-20261204`：换head64绕过FlexAttention后，detach仍在logprob的Dynamo/FakeTensor路径失败，退出1。
- `final-detach-late-20261204`：原生完成预热再在实际worker注册detach；输出/性能通过，但correctness与measured命中都是0，PARTIAL。
- detach_/result_type不做A1注册；未替换原生API来制造前向计数，保持既有C1证据。

## 2026-12-08 detach A 复验与 B 收口

评审允许 A（修复并补真实命中）或 B（拆出单独跟踪）。A 的两种机制均失败：
- 覆盖 `aten::detach`（CUDA key）破坏 cuda FakeTensor 创建（换 head64 仍复现）；
- 全局 `TorchDispatchMode` 观察委托在卡0注入后 EngineCore 崩溃：
  `could not find kernel for custom_function_call at DispatchKey.CUDA`（与 vLLM custom_op 冲突）。
因此按 **B** 收口：detach 拆出单独跟踪，维持 **C1**；observe 路径已从代码移除。
scatter_ 另在卡0重采确认仅命中 `src`（136）、`value` 0。

## 证据协议

复用项目`injection/sitecustomize.py`、`a1_aten_ops._maybe_counter`及`c2_acceptance.decide`。
package import为显式开关，不改变既有消费者默认行为；Library保存在worker全局引用。
原生与注入独立进程；基线清除注入环境变量并核验无目标注册/命中。
按worker PID记录事件；两轮warmup、一轮correctness、五轮measured。
阶段RPC快照放在计时外；生成窗口内事件才计作真实前向；snapshot_gap单独归类。
事件数、原始counter差值、阶段归因总数交叉核对。生成输出、prompt身份和logprob需完整且有限。
缺输出、NaN logprob、缺性能采样、零命中、主进程命中、伪造归因均有负例测试。
没有以采集exit0代替验收；包含零命中的联合实验总体exit1，逐算子结果分别保存。
共享卡测试的5次中位数只支撑此小模型配置，不是吞吐/长上下文压力测试。

## 可复现命令（容器内仓库根目录）

```bash
# 每次必须使用新的输出目录；默认复用仓库tiny Llama生成入口。
python3 scripts/foundation_c2_collect.py \
  --out reports/thead-foundation/c2/reproduce-group \
  --ops empty_strided,empty_like,item,_local_scalar_dense,scatter_ --sampler torch
# 上条整体预期exit1：_local_scalar_dense被item替换绕过；其他4项单独判定。
python3 scripts/foundation_c2_collect.py \
  --out reports/thead-foundation/c2/reproduce-lsd \
  --ops _local_scalar_dense --sampler torch
# detach 真实引擎 C2 已按 B 拆出单独跟踪，采集器不再接受 detach；
# A 失败证据见 ops/detach/reports/thead-ppu.md 与 .../detach-c0-20261208。
python3 -m pytest tests/unit/test_foundation_c2.py -q --disable-warnings
```

复现时重新确认物理卡占用与映射；只在本任务容器运行。脚本显式开启vLLM本地RPC的
pickle序列化以支持worker回调；没有开放网络服务或修改共享运行时。
未来工作：修复detach的Tensor subclass兼容性、在真实消费点验证其自然命中，
扩展生产模型和采样配置，并单独取证scatter overload。不要把修改模型/关闭编译后的结果外推到默认路径。
