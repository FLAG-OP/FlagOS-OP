# 寒武纪 Softmax / _softmax

面向巴合江毕设的 Cambricon MLU 实现。前向和一阶反向均由 Triton 内核执行，
不调用原生 Softmax 作为计算回退。当前开发与实测状态见 `REPORT.md`。

## 支持范围

- `aten.softmax.int` 经 composite 路径调用注册的 `aten._softmax`。
- `aten._softmax`、`aten._softmax_backward_data` 的设备实现为 A1 临时注册。
- FP32 / FP16 / BF16，正负整数维度，首维、中间维、末维；标量、空张量。
- 非连续张量在包装层显式物化；输出采用连续布局。
- Python `softmax(x, dim, dtype=...)` 支持输入类型转换及一阶梯度。
- 短行融合，超过 4096 的长行以 1024 列分块流式计算；均以 FP32 归约。
- 不提供 FP64、命名维度、out 重载、二阶梯度或其他芯片的已验证实现。

`half_to_float=True` 针对 FP16 输入、FP32 输出；原生支持情况由边界测试实测记录。
`dtype=` 的路径先转换输入，再由同精度的自研前反向计算。

## 运行

在已安装 torch_mlu、Triton 和本项目依赖的寒武纪环境内，从仓库根目录执行：

```bash
python3 ops/softmax/example.py --device mlu --golden /data/softmax-20261028/golden --output /data/softmax-20261028/results
python3 ops/softmax/script/bench_perf.py --output /data/softmax-20261028/results/benchmark.json
python3 scripts/perf_run.py --device mlu590-cambricon --group ops-softmax
```

首次生成黄金数据，之后复用不可覆盖的清单，逐文件校验 SHA256。全部验证
子命令传播退出码；性能缺失对照明确标记，不伪造结果。

## 阅读顺序

1. `reference.py`：稳定前向与梯度公式。
2. `kernel/triton_level.py`：设备索引、尾块掩码和两个计算策略。
3. `kernel/api.py`：一阶自动求导及类型转换。
4. `register.py`：注册与退出时恢复。
5. `test/` 与 `script/`：数学、原生、接口、模型和性能证据。

## 方法来源

采用标准稳定 Softmax 和标准梯度公式，沿用模板库的目录组织和分层测试思路，
实现采用标准稳定归约和梯度公式。不将标准公式、Triton 语言或模板
结构宣称为个人算法创新。
