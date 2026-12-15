# result_type · 性能

<!-- operator-reports:begin -->
## 当前平台交付导航

本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>torch（不注册）；P800 无 fp64，float64 黄金用例按设备能力 skip（7 pass / 0 fail / 1 skip）。 | [cambricon](cambricon/cambricon/README.md)<br>experimental · torch | — | — |
| 性能 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/performance.md)<br>历史基线；ops.result_type.reference=0.000429 ms（2026-10-26T03:25:54.006679+00:00）；… | [cambricon](cambricon/cambricon/performance.md)<br>历史基线；ops.result_type.reference=0.001207 ms（2026-09-23T04:13:23.374991+00:00）；… | — | — |
| 端到端 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>P800历史复验应用层等价torch API子进程PASS；按设计不注册，属直接应用消费，不声明A1注入命中或真实引擎 | [cambricon](cambricon/cambricon/e2e.md)<br>当前交付停在C0；framework脚本只有原生前向，未归因消费仓库目标实现，无基线/实现对拍，不能形成C1 | — | — |
| 证据等级 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/e2e.md)<br>C0 | [cambricon](cambricon/cambricon/e2e.md)<br>C0 | — | — |
| 验收 / 审阅 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未声明 | [cambricon](cambricon/cambricon/README.md)<br>未声明 | — | — |
| 随包发布 | — | — | [p800-kunlunxin](kunlunxin/p800-kunlunxin/README.md)<br>未列入候选包 | [cambricon](cambricon/cambricon/README.md)<br>未列入候选包 | — | — |

[开发对照](development.md) · [精度对照](accuracy.md) · [性能对照](performance.md) · [测试对照](test-report.md) · [端到端对照](e2e.md)

点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。

<a id="original-report"></a>
<!-- operator-reports:end -->

<details>
<summary>历史开发与验证记录（原有日期和平台范围）</summary>

## 性能分册: result_type

### 口径

短采样 warmup 20 + iters 100 + MLU 同步；result_type 为元数据/同步操作，
延迟绝对值小、受调度影响大，仅作可用性采样，不作门禁。

```bash
python3 script/bench_perf.py --device mlu
```

### 结果（MLU590-M9）

| 实现 | 延迟 |
|---|---|
| torch 级 | 0.0013ms |
| reference（原生） | 同量级 |

### P800（p800-kunlunxin）复验（2026-10-26）

环境：torch 2.9.0+cu129 / torch_xmlir 1.0.0.1 / Triton 3.6.0 / FlagGems 4.2.1rc0；benchmark 使用空闲物理 P800（逻辑 `cuda:1`），run C 建基线、run D 复核，所有用例偏差 ≤5.9%（0.005 ms 级分配/元数据用例绝对差 <2 µs）。口径与 MLU 相同（warmup 20 + iters 100 + 设备同步）。

| 实现 | 延迟 (ms) |
|---|---:|
| reference | 0.0004 |
| torch | 0.0004 |

reference 0.00043 ms / torch 0.00043 ms；P800 无 fp64，float64 黄金用例按设备能力 skip（7 pass / 0 fail / 1 skip）。

基线已写入 `perf/baselines/p800-kunlunxin.json`；`python3 scripts/perf_compare.py --device p800-kunlunxin` → **OK**（FAIL 0 / WARN 0 / NEW 0）。

</details>
