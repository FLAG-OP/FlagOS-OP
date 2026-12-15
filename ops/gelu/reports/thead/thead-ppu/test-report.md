# gelu · thead-ppu · 测试

<!-- profile-report:begin -->
适用范围为 `thead-ppu`，实现方式为 Triton 自研（#11/#15 防护 + geluFIX 写法规约）。

证据等级 **C1**，审阅状态 **未声明**。

- **Kernel** 最大误差 0.0009765625，确定性与输入敏感性检查通过（[来源](../../test-report.md#original-report)，定位 平头哥范围矩阵 kernel 行）
- **Op** 注册、拦截与反向检查通过（[来源](../../../REPORT.md#original-report)，定位 明确含 thead-ppu 的 op 层 结果行）
- **Framework** 小型 FFN 消费对照通过（[来源](../../../REPORT.md#original-report)，定位 明确含 thead-ppu 的 应用层 结果行）

[返回环境首页](README.md) · [查阅历史测试材料](../../test-report.md#original-report)

历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。
<!-- profile-report:end -->

## 覆盖范围和复现步骤

[历史测试](../../test-report.md#original-report)覆盖 FP32、FP16、BF16，含 5000、5120、4097 等非整倍数尾块维度、空输入、近零和非有限值。另见[方阵计时原件](../../perf_gelu_thead-ppu.json)。

从仓库根目录运行。示例的 `cuda:6` 对应历史可见卡，复测时按当前设备映射选择，输出另存新文件。

```bash
python3 ops/gelu/example.py thead-ppu
python3 ops/gelu/script/gen_golden.py --device cpu
python3 ops/gelu/script/check_accuracy.py --impl triton --device cuda:6 --flagfix-replay
python3 ops/gelu/script/bench_perf.py --device cuda:6 --json-out results/gelu-retest.json
```

| 层级 | 已有记录 | 限制 |
|---|---|---|
| Kernel | 最大误差 0.0009765625，确定性和输入敏感性通过 | 仅代表历史输入范围 |
| Op | 目标键拦截 9 次，推理模式 0 次 | 总调用数不等于消费者命中数 |
| Framework | 小型 FFN 输出差为 0，Top-1 一致 | 详见[消费者分册](e2e.md) |
