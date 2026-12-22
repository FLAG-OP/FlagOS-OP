# 算子样板（copy-paste 起点）

从仓库根目录运行以下示例，将 `sample_mul` 换成尚未创建的目标目录名。

```bash
cp -r templates/operator ops/sample_mul
cd ops/sample_mul
find . -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.md' -o -name '*.cu' -o -name '*.cpp' \) -exec sed -i 's/my_op/sample_mul/g' {} +
# 逐个把 <TODO> 替换为你的实现
```

## 复制后的 CPU 自检

从复制后的算子目录运行，需安装 torch 和 PyYAML。

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl torch --device cpu
python3 script/bench_perf.py --device cpu --shape 64 128 --dtype float32
```

这组检查用于确认文件路径、黄金生成和参考语义可用。三层验收使用设备
profile，例如 `python3 example.py p800-kunlunxin`；黄金和性能脚本的
`--device` 则使用 `cpu`、`cuda:0` 等 torch 设备名。

黄金误差类型在 `inputs_spec.yaml` 的 `metric` 中指定，逐元素有界输出用
`pointwise_abs`，乘法放大或 GEMM 用 `relative`。非有限值逐项核对
NaN 和正负无穷的位置，有限输出再按所选容差判断。生成器将 metric 和
容差写入黄金索引，检查脚本按该快照验收；历史索引使用算子默认规格。

## 目录结构

```
<你的算子名>/
├── README.md            本说明
├── __init__.py          包化入口及 PLATFORM 元数据占位
├── REPORT.md            算子总体报告（一页看全 + 交付物清单）
├── example.py           一键编排（三层一次跑完）+ perf_cases 入口
├── reference.py         fp32 语义参考——判卷标准，先写它
├── register.py          三路线注册（A1/A2/B 三选一; A1 含平台分发
│                        与 dispatch_key→backend 映射）
├── kernel/              三级实现
│   ├── torch_level.py         torch 级（ATen 组合）
│   ├── triton_level.py        Triton 级（内置 #11/#15 防护）
│   ├── backends/              平台 backend（第二平台出现时启用;
│   │     __init__.py          选择器范式见 sdpa 三平台实证）
│   └── hardware_level/        硬件级（类 C）
│       ├── kernel.cu              CUDA C++ 骨架（占位 + 要点；P800 ✗ #12）
│       ├── xtorch_binding.cpp     厂商 C++ 绑定骨架（API 位置与坑已标注）
│       └── BUILD.md               编译指南（含已验证 include 三链）
├── test/                三层测试
│   ├── kernel_level.py        算子库层直测（精度/哨兵/性能 + metrics）
│   ├── op_level.py            框架层注册/钉选/拦截
│   └── framework_level.py     应用层（复用仓库 harness）
├── goldendata/          黄金数据
│   ├── inputs_spec.yaml       声明式规格（维度/精度/数量/分布/special）
│   └── README.md              字段说明（data/ 生成物不入库）
├── script/              工具脚本
│   ├── gen_golden.py          黄金生成（按规格，含 sha256 索引）
│   ├── check_accuracy.py      精度测试（读黄金 → 按容差判定）
│   └── bench_perf.py          reference 计时（短采样 + 同步）
└── reports/             交付报告模板（四件套）
    ├── development.md         开发报告（7 章）
    ├── test-report.md         测试报告（范围矩阵）
    ├── accuracy.md            精度分册
    └── performance.md         性能分册
```

结构与已填范本 [softmax-fullstack](../../examples/softmax-fullstack/)
采用相同目录约定。样板 reference、torch 和 Triton 都以逐元素乘法演示，
复制后应一起替换为目标语义。op/framework 层在完成前会显式报未实现。

## 开发顺序

1. **先写 `reference.py`**——语义没定清楚之前不要写 kernel
2. 补 `goldendata/inputs_spec.yaml` 并
   `python3 script/gen_golden.py --device cpu`——黄金先行，任何实现
   出来就有判卷标准
3. 实现三级 kernel 中需要的级别，
   `python3 test/kernel_level.py <profile>` 全绿（该脚本接收位置参数）；
   三层就绪后 `python3 example.py <profile>` 一键跑完
4. `python3 script/check_accuracy.py --impl <级别> --device <torch设备>` 过黄金
5. 选路线（`register.py` 三选一）后，先用本算子目录的
   `python3 example.py <profile>` 运行三层一键编排。
   `test/op_level.py` 和 `test/framework_level.py` 通过 `run(profile)` 被
   `example.py` 加载，没有独立 CLI。仓库根目录 `run.py` 只运行中央
   route 教学矩阵，不会自动发现 `ops/<新算子>/test/*`；若要纳入中央矩阵，
   还需显式接入对应 route dispatcher/registry。
6. `script/bench_perf.py` 默认测量 reference，交付时补齐候选和 native 对照；把 `example.py` 的 `perf_cases` 登记
   进 `common/perf_registry.py`，进回归门禁
7. 填交付报告四件套（REPORT + development + test-report + 分册）；
   已填范本: [softmax development](../../examples/softmax-fullstack/reports/development.md)

## 设计参考（相关工作）

| 来源 | 借鉴点 |
|---|---|
| KernelBench | 声明式 problem 规格（shape/dtype 显式）→ `inputs_spec.yaml` |
| ONNX Runtime test-data | 输入/期望作为数据目录 + 哈希索引 → `goldendata/` |
| CUTLASS | 测试 harness 与数据分离 → `test/` 与 `goldendata/` 分开 |
| FlagGems | pytest 风格多 shape×dtype 精度断言 → `check_accuracy.py` |
| 本库实测 | #11 device 上下文 / #15 尾块与 autotune 两条硬约束内置 |

## 三条硬约束（违反必错）

1. **Triton 启动必须包 device 上下文**（[#11](../../docs/known-issues.md)）
2. **尾块归约要安全**: N 非 BLOCK 整倍数时 masked load + `tl.sum` 被污染，
   `other`/`tl.where` 均救不了——pad 或两阶段（[#15](../../docs/known-issues.md)）
3. **不要 `@triton.autotune`**: 本栈会选出非法 `num_warps=5`，
   不可复现（#15b）


## 与 ops/ 实际交付的对齐（2026-10 范式更新）

已交付算子提供了以下接入示例：

1. **包化**（`__init__.py`）: 多算子同进程时顶层名 register/kernel
   互相遮蔽——包态 `from ops.<算子名> import register_a1` 根治;
   单算子脚本模式不变（实证: sdpa/reports/e2e_mini_llm.md 三缺陷）
2. **平台分发**（register.py）: `register_a1(dispatch_key, counter,
   impl, platform)`; torch_npu 栈拦截点 **AutogradPrivateUse1**
   （PrivateUse1 永不命中——sdpa 开发报告 §3.1 dispatch 证据链）
3. **backends/ 选择器**: 第二平台出现且平台绑定清单结构性分叉时
   启用（范式: sdpa 三平台 kernel/backends/）; 单平台保持
   triton_level.py 顶层实现
4. **智能路由**（可参考 [SDPA 路由实现](../../ops/sdpa/kernel/auto_dispatch.py)
   自行添加，模板未提供）: 大 shape 截流原生——
   生产链端到端 0.99x 原生（sdpa e2e 实证）; 须注意 aten 注册内
   转发原生会无限递归, 用函数层 patch（sdpa 教训）

参考样例见 [SDPA 的多平台路由](../../ops/sdpa/) 和
[embedding 的原生委托与统一入口](../../ops/embedding/)。

## 交付自查清单（合并前逐项打勾）

> 2026-10-07 全库审计后新增——审计发现 13 算子缺包化入口、多平台
> 算子缺 PLATFORM/MERGE 文档。后续作者请勿再欠账:

- [ ] 核心八件: README / REPORT / `__init__.py`（包化入口） /
      reference / register / example / kernel/ / test/
- [ ] 三层测试: test/{kernel,op,framework}_level.py 全绿
- [ ] 在 `REPORT.md` 和 catalog 逐 profile 记录消费者、目标实现的命中阶段、输出对拍与证据等级，
      见[应用验证说明](../../docs/testing.md#framework)
- [ ] 性能对照: script/bench_perf.py（native 参照必备）+ reports/ 四件套
- [ ] 黄金: goldendata/ + script/check_accuracy.py 全过
- [ ] 算子目录: `ops/catalog.yaml` 已登记，且
      `python3 scripts/build_ops_index.py --check` 通过
- [ ] CI `ops-packaging` 已通过 CPU 包导入检查。涉及昇腾同进程注册时，
      在仓库根目录运行 `python3 ops/test_packaging.py`，核对
      [NPU 双算子回归结果](../../docs/operator-catalog.md#ascend-packaging)。
- [ ] 多平台时: PLATFORM.md（绑定清单）+ MERGE.md（七步流程）
- [ ] 署名: 使用实际贡献者的 commit 作者和邮箱，按项目贡献指南记录来源
