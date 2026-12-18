# spmm · 精度

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | [ascend910](ascend/ascend910/README.md)<br>index_add 组合自建（searchsorted 行展开 + fp32 累加分块; SPMM_ASCEND_CHUNK_ELEMS; 原生 Spar… | [thead-ppu](thead/thead-ppu/README.md)<br>index_add 组合自建（COO gather + fp32 累加） | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>index_add 组合自建 + fp32 累加分块（SPMM_P800_CHUNK_ELEMS; 原生 cusparseCreate 全 dtype 失… | — | — | — |
| 黄金 | [ascend910](ascend/ascend910/accuracy.md)<br>✅ 24/24 PASS, worst 3.906e-3 | [thead-ppu](thead/thead-ppu/accuracy.md)<br>24/24 PASS，报告 worst=9.533e-4 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>✅ spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03 | — | — | — |
| 精度 | [ascend910](ascend/ascend910/accuracy.md)<br>loss abs=0，dW rel=0.0137680，grad rel=8.37049e-7；GEMM 档容差 rel=0.05 | [thead-ppu](thead/thead-ppu/accuracy.md)<br>24/24 PASS，报告 worst=9.533e-4；黄金实测记录，容差规则见精度分册，未将阈值作为误差 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/accuracy.md)<br>spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03 | — | — | — |
| 端到端 | [ascend910](ascend/ascend910/e2e.md)<br>kernel/op/framework 三层测试全绿 + 2 层 GCN consumer 基线/注入双跑（Ascend910_9382, 2026-12… | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1最小消费者。fp32两层GCN（4k节点）独立子进程双跑，baseline命中0/injected命中10；输出diff=2.2352e-8，2步传播… | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>最小消费者；✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次 | — | — | — |
| 证据等级 | [ascend910](ascend/ascend910/e2e.md)<br>C1 | [thead-ppu](thead/thead-ppu/e2e.md)<br>C1 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/e2e.md)<br>C1 | — | — | — |
| 验收 / 审阅 | [ascend910](ascend/ascend910/README.md)<br>PASS | [thead-ppu](thead/thead-ppu/README.md)<br>未声明 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>未声明 | — | — | — |
| 随包发布 | [ascend910](ascend/ascend910/README.md)<br>候选实测，尚未批准 | [thead-ppu](thead/thead-ppu/README.md)<br>候选实测环境 thead-ppu-c2，尚未批准 | [p800-kunlunxin-gems5](kunlunxin/p800-kunlunxin-gems5/README.md)<br>候选实测，尚未批准 | — | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 精度分册: spmm（2026-11-25/27）

### 容差依据（docs/acceptance.md 唯一权威表）

- pointwise 有界输出 → abs: fp32=1e-5(2e-5) / fp16|bf16=1e-2
- GEMM/乘加放大形态 → rel: 5e-2（除以 max|ref|）

### 黄金校验（真机 cuda:6）

```
native: spmm: native @ cuda:6 24 / 24 PASS, worst=9.533e-04
```

### 反向溢出回归（2026-11-27）

CSR 非零值 `1`，上游 fp16 梯度 `[2,2]`，dense 值 `[60000,-60000]`：
`d_vals` 在 fp32 乘加域归约后为 `0`，`dB[0]=[2,2]`；无 fp16 NaN。

### 误差来源说明

- bf16 量化噪声 ~1e-2（容差档依据）; 参考实现 fp64 内部 + cast 回,
  不把量化噪声当实现误差;
- 累加型算子（稀疏累加（fp32 累加 + fp64 参考判卷））以独立高精度参考判卷, 消除累加序噪声。

### 边界记录

- 非有限值 parity 以官方 CPU ATen 为锚（+inf 行为的平台分化见 PLATFORM.md）。

### p800-kunlunxin-gems5（2026-11-30, 真机物理 XPU2）

```
spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03
```

（CPU 权威黄金 24 例; worst 3.906e-3 出自 bf16 档, 5e-2 rel 判卷内。）

反向溢出回归（fp16 `2*60000 + 2*(-60000)`）: fp32 域归约, `d_vals=0`、
无 NaN。累加分块（每块 ≤ 4096×16）与不分块 diff=0（fp32 累加域, 等价）。


### Ascend 910（2026-12-08, issue #74）

- CPU 黄金（24 例, fp64 参考）: 24/24 PASS, worst 3.906e-3（GEMM 5e-2 档）。
- kernel 层多 shape/三 dtype（修订轮）: max_err 1.95e-3（早期轮 7.57e-4,
  同为 fp16 判卷档内）；空行/重复列/无序索引对拍；fp16 反向溢出反例
  （2*60000 + 2*(-60000)）fp32 域归约后 d_vals=0、无 NaN。
- 分块 vs 不分块（修订轮）: diff 2.38e-7（早期轮 4.77e-7；fp32 累加
  分组噪声）。
- 训练步（修订 SHA `86f67b4`）: loss_rel=0, dW_rel 1.38e-2（分块）/
  1.02e-2（不分块）, grad_rel 8.4e-7；均在 GEMM 5e-2 档内。

</details>
