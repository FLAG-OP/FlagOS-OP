# 真武810E / _local_scalar_dense 适配报告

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

参考：当前基线 ops/_local_scalar_dense/kernel/torch_level.py、register.py；PR42 head 09a8a4af7e1f8410f24d170d9621bf20bd193744，merge 59f5fdf202b293b456e5d3ea50fd90e146faabf2；PR34 head 967570c84a58182692bac0f17a2ab49530583c6a 的注册/测试差异。

## 实现与接入

阻塞 CPU 拷贝后调用 CPU aten::_local_scalar_dense；本栈非空多元素返回首元素，区别于 item；空张量按原生报错。

入口：`ops._local_scalar_dense.register_a1("CUDA", counter=..., platform="thead-ppu")`。Library引用须保留；原生baseline在全新子进程采集。
这是运行时原生CPU委托，不是自研kernel。注册只在CUDA，CPU提取不重入；阻塞to-CPU提供同步。

## 范围

dense strided 范围；契约对照覆盖 bool,uint8,int8/16/32/64,fp16,bf16,fp32,fp64,complex64/128（按算子适用项）、零维/空/非连续。分配算子不比较未初始化值。sparse/quantized未声明支持。

## 实际验证

- 原有每算子example三层脚本成功；detach_/result_type的op阶段是拒绝注册契约，不计作A1命中。
- 黄金：**36 pass / 0 fail / 0 skip**。
- 契约：39条原生记录；前7个算子原生/direct/A1分别独立进程比较（不可注册项仅前两路）。
- 8算子C1消费者：native/direct/registered三进程输出相同；6个A1计数>0；另外2个明确直调计数>0。
- scatter另有41直调+14边界、41注册命中、3种seed独立进程对照、7项CPU元数据测试、11种错误独立子进程验证。
- 本报告只描述适用范围；C2未执行。scatter完成27组FlagGems4.2.0/原生/本实现精确对照；前7个算子该版本无公开实现，第三方对照不适用。

```bash
python3 ops/_local_scalar_dense/example.py thead-ppu-sail161
python3 ops/_local_scalar_dense/script/gen_golden.py --device cpu
python3 ops/_local_scalar_dense/script/check_accuracy.py --impl torch --device cuda:0
python3 -m pytest tests/test_thead_foundation.py -q --disable-warnings
python3 ops/scatter_/test/thead_contract.py
python3 tests/thead_foundation_consumer.py
python3 scripts/perf_run.py --device thead-ppu-sail161 --pattern ops._local_scalar_dense.
```

## 性能

每用例独立子进程，warmup20/iters100、计时前后同步。scatter两路都包含clone重置，
因此是**重置在内的调用延迟**，非纯kernel时间；其余遵循各算子既有perf_cases。
元数据/分配/标量操作只报告延迟，不声称kernel加速。

| 用例 | 延迟µs |
|---|---:|
| ops._local_scalar_dense.reference | 10.533 |
| ops._local_scalar_dense.torch | 12.809 |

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

- `ops/_local_scalar_dense/MERGE.md`
- `ops/_local_scalar_dense/PLATFORM.md`
- `ops/_local_scalar_dense/REPORT.md`
- `ops/_local_scalar_dense/kernel/torch_level.py`
- `ops/_local_scalar_dense/reference.py`
- `ops/_local_scalar_dense/register.py`
- `ops/_local_scalar_dense/reports/thead-accuracy.md`
- `ops/_local_scalar_dense/reports/thead-development.md`
- `ops/_local_scalar_dense/reports/thead-performance.md`
- `ops/_local_scalar_dense/reports/thead-ppu.md`
- `ops/_local_scalar_dense/reports/thead-test-report.md`
- `ops/_local_scalar_dense/test/kernel_level.py`

公共接入/测试：`common/thead.py`、`common/perf_registry.py`、`ops/catalog.yaml`、
`configs/devices/thead-ppu-sail161.yaml`、`configs/env/thead-ppu-sail161.lock.yaml`、
`tests/test_thead_foundation.py`、`tests/thead_foundation_consumer.py`。

契约对照共39项，其中1项预期拒绝；均与原生一致，预期拒绝不计测试失败。

基础设施：261 pass / 1 skip / 0 fail；skip为PPU在位时平台拒绝分支不可达。
包化扫描25/25；evidence_check、环境锁核对和生成索引检查通过。

## 2026-12-04 C2 实测更新（thead-ppu-sail161）

真实 vLLM 0.10.0 V1 / tiny Llama 随机权重 / FP16 / TP1 / eager / PyTorch sampler。
运行：`final-lsd-20261204`；6条prompt，每条8个token；2轮预热、1轮correctness、5轮measured。
正确性输出逐位相同，prompt logprob max abs diff为0。
correctness命中 **34**，measured命中 **170**，
主进程和RPC间隙不计入真实生成；计数raw事件与阶段窗口独立核对。
延迟baseline **49.249 ms**、inject **50.453 ms**，
比例 **1.0244**，性能门禁 **OK**。
状态：**PASS，C2 complete-pending-review**。
详见 [结构化C2证据](c2-thead-ppu.json) 与 [共同C2报告](../../../reports/thead-foundation/c2/README.md)。
这是对本报告较早“C2未执行”状态的更新；不改变原有算子支持范围或性能不足结论。

本项必须与item替换分开验证；联合注入的零命中记录保留。
