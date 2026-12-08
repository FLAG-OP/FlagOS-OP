# 真武810E / scatter_ 适配报告

日期：2026-12-03；项目分类：多精度与训练算子。基线 `a19d4562b842714c0f3e93f43f2de470373fd886`。
状态：**实现完成（下述支持范围）；真武设备功能验证通过；待项目验收**。
报告总状态 **PARTIAL**：功能范围PASS、首份基线独立复测PASS；历史版本对比和C2未完成。
证据等级 **C1**；不声称真实vLLM C2或相对历史版本无回归。
consumer_type: buffer-token-mask-mini；engine: vendor PyTorch 2.7.0；profile: thead-ppu-sail161。

## 环境与来源

`thead-ppu-sail161`：独立rootless容器，物理卡11→逻辑cuda:0；
Python3.12.3 / 厂商torch2.7.0 / Triton3.3.0+gitd63d56cc / SDK1.6.1。
镜像与来源见 [环境证据](../../../reports/thead-foundation/environment.json)。
与原thead-ppu锁的软件栈不同，不覆盖历史数据。

参考：PR62 ffb04d32fd4266085dc5ed42a5ddce1d97d80424 的 ops/scatter_/{kernel/triton_level.py,validation.py,register.py,test/,script/,goldendata/}；PR63 762d0f482f5128640ed3184b069aa761d5f7903d 的 kernel/triton_level.py、validation.py、register.py、PLATFORM.md；FlagGems4.2.0 ops/scatter.py 只读参考（hash见environment.json）。

## 实现与接入

基于 PR62 的 int64 stride 地址计算，PPU Triton 256-lane masked tile，标量先按目标dtype转设备单元素buffer；调用前 bounds reduction+同步，无覆盖overload内fallback。

入口：`ops.scatter_.register_a1("CUDA", counter=..., platform="thead-ppu")`。Library引用须保留；原生baseline在全新子进程采集。
覆盖overload内没有原生fallback。reduce重载保持原生。预检查含同步，测量慢于原生约8倍；不声明加速。

## 范围

src/value 两个 overload；reduce/value_reduce 未接管，保留原生，不计入开发完成。支持 bool,uint8,int8/16/32/64,fp16,bf16,fp32,fp64；任意rank、负dim、空index、零维、非连续和storage offset。复杂/量化dtype、overlap/alias、lazy view、deterministic模式明确拒绝；direct推理限定，A1反向/leaf保护验证。重复index只断言允许winner集合。

## 实际验证

- 原有每算子example三层脚本成功；detach_/result_type的op阶段是拒绝注册契约，不计作A1命中。
- 黄金：**41 pass / 0 fail / 0 skip**。
- 契约：41条原生记录；前7个算子原生/direct/A1分别独立进程比较（不可注册项仅前两路）。
- 8算子C1消费者：native/direct/registered三进程输出相同；6个A1计数>0；另外2个明确直调计数>0。
- scatter另有41直调+14边界、41注册命中、3种seed独立进程对照、7项CPU元数据测试、11种错误独立子进程验证。
- 本报告只描述适用范围；C2未执行。scatter完成27组FlagGems4.2.0/原生/本实现精确对照；前7个算子该版本无公开实现，第三方对照不适用。

```bash
python3 ops/scatter_/example.py thead-ppu-sail161
python3 ops/scatter_/script/gen_golden.py
python3 ops/scatter_/script/check_accuracy.py --impl triton --device thead-ppu-sail161
python3 -m pytest tests/test_thead_foundation.py -q --disable-warnings
python3 ops/scatter_/test/thead_contract.py
python3 tests/thead_foundation_consumer.py
python3 scripts/perf_run.py --device thead-ppu-sail161 --pattern ops.scatter_.
```

## 性能

每用例独立子进程，warmup20/iters100、计时前后同步。scatter两路都包含clone重置，
因此是**重置在内的调用延迟**，非纯kernel时间；其余遵循各算子既有perf_cases。
元数据/分配/标量操作只报告延迟，不声称kernel加速。

| 用例 | 延迟µs |
|---|---:|
| ops.scatter_.flaggems.128x4096 | 51.861 |
| ops.scatter_.flaggems.7x1031 | 52.875 |
| ops.scatter_.torch.128x4096 | 12.544 |
| ops.scatter_.torch.7x1031 | 12.658 |
| ops.scatter_.triton.128x4096 | 102.683 |
| ops.scatter_.triton.7x1031 | 98.818 |

`bench_dispatch --route a1`样例：直调133.7µs，注册143.5µs，差约9.8µs（7%）；
这是GELU样例的环境参考，不归因于本算子的分发开销。
首次采样20条NEW，随后保存此新profile的首份基线，并以独立采样比较：
**20 OK / 0 FAIL / 0 WARN / 0 NEW**。分配view身份修正后重测相关用例仍通过。
基线位于`perf/baselines/thead-ppu-sail161.json`，没有覆盖其他profile。
这证明本次初始基线的重复测量稳定性，不证明相对历史已交付版本无回归或优于原生。

## 证据与遗留

[共同报告](../../../reports/thead-foundation/README.md)、
[性能原始记录](../../../reports/thead-foundation/performance.json)、
[消费者证据](../../../reports/thead-foundation/consumer/results.json)。
实现/测试修改见当前git diff及同目录test、reports；历史平台报告保留。
待项目审阅：上述支持边界、原生委托验收口径、慢于原生的性能、首份基线和真实引擎C2。


## 本次修改清单与最终检查

- `ops/scatter_/MERGE.md`
- `ops/scatter_/PLATFORM.md`
- `ops/scatter_/README.md`
- `ops/scatter_/REPORT.md`
- `ops/scatter_/__init__.py`
- `ops/scatter_/example.py`
- `ops/scatter_/goldendata/.gitignore`
- `ops/scatter_/goldendata/README.md`
- `ops/scatter_/goldendata/inputs_spec.yaml`
- `ops/scatter_/kernel/torch_level.py`
- `ops/scatter_/kernel/triton_level.py`
- `ops/scatter_/reference.py`
- `ops/scatter_/register.py`
- `ops/scatter_/reports/accuracy.md`
- `ops/scatter_/reports/development.md`
- `ops/scatter_/reports/performance.md`
- `ops/scatter_/reports/test-report.md`
- `ops/scatter_/reports/thead-accuracy.md`
- `ops/scatter_/reports/thead-development.md`
- `ops/scatter_/reports/thead-performance.md`
- `ops/scatter_/reports/thead-ppu.md`
- `ops/scatter_/reports/thead-test-report.md`
- `ops/scatter_/script/bench_perf.py`
- `ops/scatter_/script/check_accuracy.py`
- `ops/scatter_/script/gen_golden.py`
- `ops/scatter_/test/cases.py`
- `ops/scatter_/test/edge_cases.py`
- `ops/scatter_/test/framework_level.py`
- `ops/scatter_/test/kernel_level.py`
- `ops/scatter_/test/op_level.py`
- `ops/scatter_/test/thead_contract.py`
- `ops/scatter_/test/thead_errors.py`
- `ops/scatter_/test/threeway.py`
- `ops/scatter_/validation.py`

公共接入/测试：`common/thead.py`、`common/perf_registry.py`、`ops/catalog.yaml`、
`configs/devices/thead-ppu-sail161.yaml`、`configs/env/thead-ppu-sail161.lock.yaml`、
`tests/test_thead_foundation.py`、`tests/thead_foundation_consumer.py`。

11类错误各独立PPU子进程验证，目标未改写；`python3 ops/scatter_/test/thead_errors.py`：11 pass/0 fail。

基础设施：261 pass / 1 skip / 0 fail；skip为PPU在位时平台拒绝分支不可达。
包化扫描25/25；evidence_check、环境锁核对和生成索引检查通过。

## 2026-12-04 C2 实测更新（thead-ppu-sail161）

真实 vLLM 0.10.0 V1 / tiny Llama 随机权重 / FP16 / TP1 / eager / PyTorch sampler。
运行：`final-no-detach-20261204`；6条prompt，每条8个token；2轮预热、1轮correctness、5轮measured。
正确性输出逐位相同，prompt logprob max abs diff为0。
correctness命中 **17**，measured命中 **85**，
主进程和RPC间隙不计入真实生成；计数raw事件与阶段窗口独立核对。
延迟baseline **50.877 ms**、inject **59.405 ms**，
比例 **1.1676**，性能门禁 **OK**。
状态：**PASS，C2 complete-pending-review**。
详见 [结构化C2证据](c2-thead-ppu.json) 与 [共同C2报告](../../../reports/thead-foundation/c2/README.md)。
这是对本报告较早“C2未执行”状态的更新；不改变原有算子支持范围或性能不足结论。

C2计数为算子族总计，未独立归因src/value两个overload；不得将两者C1支持范围自动扩大为各自C2。

## 2026-12-05 平台整合与 overload 归因

`ops/scatter_/` 现为对外唯一公共包入口：`register_a1(platform=...)` 按平台选择
后端，公共 `reference.py` / `validation.py` / 黄金规格 / `example.py` 保留一份；
内核按平台分文件 `kernel/thead_ppu.py`（真武）、`kernel/p800_kunlunxin.py`（P800，
承载自 PR #62）、`kernel/ascend910.py`（昇腾，承载自 PR #63）。选择某平台时只加载
该平台内核与其运行时，平台隔离回归见 `tests/unit/test_scatter_platform_select.py`。

本次真实 vLLM 重采将 `scatter_.src` 与 `scatter_.value` 分别计数：
**src 命中 136 次，value 命中 0 次**，模型实际只走
`scatter_.src`。族级 correctness 17 / measured 85，
输出与 logprob 一致，性能门禁 OK。

证据：`reports/c2-thead-ppu.json`（run `overload-scatter-20261205`）。
