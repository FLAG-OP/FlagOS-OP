# _local_scalar_dense · 算子使用与交付

<!-- operator-reports:begin -->
## 公共契约与使用入口

覆盖 item 底层的稠密标量私有原语。

数学与输入语义见 [独立参考实现](reference.py)，调用示例见 [example.py](example.py)，注入接口见 [register.py](register.py)。

输入 dtype、shape、布局、前反向及回退支持按下表各 profile 分别说明。开发验证可在仓库根目录运行 `python3 ops/_local_scalar_dense/example.py <profile>`，发布包的安装与启用方式见 [安装说明](../../docs/installation.md)。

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

## _local_scalar_dense（host 标量算子）

`aten::_local_scalar_dense` 的 MLU（Cambricon）实现，路线 **A1**，
**torch 级**（无 Triton / 硬件级）。

### 定位

| 项 | 值 |
|---|---|
| 宿主 | `torch._local_scalar_dense` |
| 语义 | item 的底层原语：单元素稠密张量 → host 标量 |
| 判定 | 标量值相等 + Python 类型 + 多元素报错 |

### 运行方式

```bash
cd ops/_local_scalar_dense
python3 example.py cambricon
python3 test/kernel_level.py cambricon
python3 test/op_level.py cambricon
python3 test/framework_level.py cambricon
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl torch --device mlu
python3 script/bench_perf.py --device mlu
```

### 关键点

1. 注册：aten::_local_scalar_dense@AutogradPrivateUse1（兼容 PrivateUse1；拦截 1 次）。
2. 判定：标量值相等 + Python 类型 + 多元素报错。
3. 无 Triton/硬件级（该类算子没有可编译的元素级设备码）。

### 注册契约（2026-10-12）

`register_a1` 统一支持 `counter` 与显式 `platform`：

```python
register_a1(
    dispatch_key="AutogradPrivateUse1",
    counter={"n": 0},
    platform="cambricon",
)
```

- canonical key：`AutogradPrivateUse1`
- 兼容旧 profile / 脚本态 key：`PrivateUse1`
- 实现导入：包态优先，单算子脚本态 fallback
- 包入口：`from ops._local_scalar_dense import register_a1`

详见 [REPORT.md](REPORT.md)。

</details>
