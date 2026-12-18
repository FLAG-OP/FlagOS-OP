# type_as · 算子使用与交付

<!-- operator-reports:begin -->
## 公共契约与使用入口

把 tensor 转换到另一个 tensor 的 dtype，并留在原设备。

数学与输入语义见 [独立参考实现](reference.py)，调用示例见 [example.py](example.py)，注入接口见 [register.py](register.py)。

输入 dtype、shape、布局、前反向及回退支持按下表各 profile 分别说明。开发验证可在仓库根目录运行 `python3 ops/type_as/example.py <profile>`，发布包的安装与启用方式见 [安装说明](../../docs/installation.md)。

## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>Triton；目标 bf16 在 P800 走原生 type_as 兜底：fp16→bf16 store 实测 misaligned，fp32→bf16… | [cambricon](reports/cambricon/cambricon/README.md)<br>A1 · Triton | — | — |
| dtype | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>P800目标bf16走原生type_as，fp16→bf16 store曾misaligned、fp32→bf16有舍入差；其余dtype走Triton | [cambricon](reports/cambricon/cambricon/development.md)<br>历史测试表列出 float32, float16, bfloat16；具体方向、布局和容差见定位章节，不外推所有输入 | — | — |
| shape / 布局 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>当前测试定义(64,1024)、(1,14336)、(8,5000)、(128,5120)、(7,4097)的三dtype源/目标组合；仅说明代码范围，非… | [cambricon](reports/cambricon/cambricon/development.md)<br>历史报告覆盖14336/5000/5120/4097非整倍数维及转置、permute、步长、expand、channels_last，stride与原生一致 | — | — |
| 注册与分发 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>AutogradCUDA（兼容 CUDA；profile dispatch_key=CUDA） | [cambricon](reports/cambricon/cambricon/development.md)<br>AutogradPrivateUse1（兼容 PrivateUse1） | — | — |
| 前向 / 反向 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/development.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/development.md)<br>暂无独立摘要 | — | — |
| Kernel | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Op | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS；拦截 8 次 | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS | — | — |
| Framework | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/test-report.md)<br>PASS（等价 torch API 子进程） | [cambricon](reports/cambricon/cambricon/test-report.md)<br>PASS（vLLM 未安装） | — | — |
| 黄金 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>111/111，0 fail | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>111/111 | — | — |
| 精度 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/accuracy.md)<br>暂无独立摘要 | [cambricon](reports/cambricon/cambricon/accuracy.md)<br>FP32、FP16、BF16 对照原生和 FlagGems to_copy 的最大误差均为 0，111 组黄金通过。 | — | — |
| 性能 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.type_as.reference=0.21327 ms（2026-10-26T03:26:17.529304+00:00）；ops.t… | [cambricon](reports/cambricon/cambricon/performance.md)<br>历史基线；ops.type_as.reference=0.183849 ms（2026-09-23T04:01:42.526917+00:00）；ops.… | — | — |
| 端到端 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>最小消费者范围。PASS（等价 torch API 子进程） | [cambricon](reports/cambricon/cambricon/e2e.md)<br>最小消费者范围。PASS（vLLM 未安装） | — | — |
| 证据等级 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/e2e.md)<br>C1 | [cambricon](reports/cambricon/cambricon/e2e.md)<br>C1 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](reports/cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](reports/kunlunxin/p800-kunlunxin/README.md)<br>候选实测，尚未批准 | [cambricon](reports/cambricon/cambricon/README.md)<br>候选实测，尚未批准 | — | — |

[开发对照](reports/development.md) · [精度对照](reports/accuracy.md) · [性能对照](reports/performance.md) · [测试对照](reports/test-report.md) · [端到端对照](reports/e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## type_as（算子库层 / 框架层 / 应用层）

`aten::type_as` 的 MLU（Cambricon）实现，路线 **A1 · torch 算子替换**，
开发级别 **Triton 级**。骨架从 [templates/operator](../../templates/operator/)
复制并按算子改造。

### 定位

| 项 | 值 |
|---|---|
| 宿主 | 标准 aten 算子（`torch.Tensor.type_as`） |
| 路线 | A1：`register_a1(dispatch_key="AutogradPrivateUse1", counter=None, platform=None)`；兼容 `PrivateUse1` |
| 设备 | `cambricon`（MLU590-M9，PrivateUse1=mlu），profile 见 [configs/devices/cambricon.yaml](../../configs/devices/cambricon.yaml) |
| 语义 | `out = self.to(other.dtype)`，留在 `self.device`；同 dtype 返回 `self` |

### 运行方式

```bash
cd ops/type_as
python3 example.py cambricon                    # 一键三层

python3 test/kernel_level.py cambricon          # 算子库层：精度/哨兵/性能
python3 test/op_level.py cambricon              # 框架层：aten 注册+拦截
python3 test/framework_level.py cambricon       # 应用层（子进程）

python3 script/gen_golden.py --device cpu       # 黄金（CPU 参考）
python3 script/check_accuracy.py --impl triton --device mlu
python3 script/bench_perf.py --device mlu --impl triton
```

### 预期输出

```
1/3 算子库层 PASS  {'ok': True, 'max_err': 0.0, ...}
2/3 框架层   PASS  {'ok': True, 'registered': 'aten::type_as@AutogradPrivateUse1（兼容 PrivateUse1）', ...}
3/3 应用层   PASS  {'ok': True, 'calls': 1, 'output_match': True, ...}
```

### 关键点 / 坑

1. **#11**: Triton 启动包 `torch_device_fn.device(self.device)`，否则首次后静默 no-op。
2. 无 `tl.sum`，**#15a 尾块归约坑不适用**；不用 `@triton.autotune`（#15b）。
3. 非 dense 的 fp16/bf16→fp32（窄→宽）有 MLU codegen bug，走 `out.copy_(self)`
   兜底；dense/affine 路径不受影响。
4. MLU 栈要求**先 `import torch` 再导入 triton**（否则 torch.library 的
   triton 命名空间重复注册）；已在 `common/device.py` 处理。
5. 本机未装 vLLM，应用层用等价 torch API 的**子进程**验证（注册不跨进程
   传播这一核心难点仍被覆盖），vLLM 到位后替换 `_app_child` 即可。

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
- 包入口：`from ops.type_as import register_a1`

详见 [REPORT.md](REPORT.md) 与 [reports/](reports/)。

</details>
