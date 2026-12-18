# 算子开发脚手架

## 用 LLM 整理交付文档

在仓库根目录调用 [`$flagos-op-docs`](skills/flagos-op-docs/SKILL.md)。
其他助手可以直接读取该文件，输入算子目录名、环境名和已有实验路径。

> 请使用 `$flagos-op-docs` 整理 `gelu` 的 `thead-ppu` 资料。核对测试与性能来源，
> 对无法确认的结论保留缺项。只审阅，不改动已有报告。

写新报告时，可将任务改成“根据附带的实验 JSON 补写当前环境的精度与性能分册，更新摘要并校验横表”。
核对单个环境使用 `python3 scripts/check_operator_docs.py --operator gelu --profile thead-ppu`。
默认输出结构错误和可补录项，`--strict` 同时将草稿和缺项视为非零退出。

[算子首页范本](OPERATOR.md) · [交付总结](REPORT.md) · [平台绑定](PLATFORM.md) · [合入记录](MERGE.md) · [环境首页和五分册](reports/_platform/README.md)

[平头哥 GELU 填写示例](../../ops/gelu/reports/thead/thead-ppu/README.md)展示如何区分已归档结果、代码判据和缺失原始记录。
新算子的分组和接入路线初始为空，确认后再填写 `group` 和 `route`。

<!-- operator-reports:begin -->
## 六平台交付范围

每个已实现 profile 独立登记证据，硬件与运行时以设备 profile 为准。公共契约与平台实验分别维护。

| 验收项目 | 昇腾 910C | 真武 810E | 昆仑芯 P800 | 寒武纪 MLU590 | 壁仞 166M | 燧原 GCU |
|---|---|---|---|---|---|---|
| 环境与实现 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| dtype | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| shape / 布局 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| 注册与分发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| 前向 / 反向 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| Kernel | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| Op | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| Framework | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| 黄金 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| 精度 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| 性能 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| 端到端 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| 证据等级 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| 验收 / 审阅 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |
| 随包发布 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 | 待开发 |

资料组织见 [平台交付模板](reports/_platform/README.md)。未填实验结果不代表通过，随包发布另需安装验收。
<!-- operator-reports:end -->


## 创建或扩展算子

从仓库根目录创建开发工作区。已有算子使用同一命令添加平台，既有实现与历史报告会保留。

```bash
python3 scripts/new_operator.py --operator my_new_op --profile thead-ppu
python3 ops/my_new_op/example.py thead-ppu
```

命令生成尚未验收的模板，第二条用于实现完成后的本地测试，模板中的 TODO 和 NotImplementedError 必须先完成。创建成功不代表测试通过。重复 profile、同名非算子目录、未知环境或非法名称会报错并保留现有文件。

新目录暂不加入已交付 catalog 或发布包。完成后按[证据维护与登记](reports/_platform/evidence.md)填写证据、删除开发中状态并登记平台。新算子选择中央已有分组并加入 `configs/operator_catalog.yaml` 的 `operator_order`，新增分组同时填写元数据。生成器会从 profile manifest 聚合已登记证据。

脚手架将 `OPERATOR.md` 生成为算子首页，替换算子、平台家族和环境标识，并把草稿横表链接到环境分册。文档 Skill 保留在模板目录。新增平台时不覆盖既有算子文件。

### 目录结构

```
<你的算子名>/
├── README.md            公共契约、示例与交付导航（由 OPERATOR.md 创建）
├── PLATFORM.md          平台绑定、注册和回退差异
├── MERGE.md             多平台合入与兼容性记录
├── __init__.py          包化入口（多算子同进程: from ops.<算子名> import ...）
├── REPORT.md            算子总体报告（一页看全 + 交付物清单）
├── example.py           一键编排（三层一次跑完）+ perf_cases 入口
├── reference.py         fp32 语义参考——判卷标准，先写它
├── register.py          三路线注册（A1/A2/B 三选一; A1 含平台分发
│                        与 dispatch_key→backend 映射）
├── kernel/              三级实现
│   ├── torch_level.py         torch 级（ATen 组合）
│   ├── triton_level.py        Triton 级（内置 #11/#15 防护 + PLATFORM
│   │                          元数据 + 调用守卫）
│   ├── backends/              平台 backend（第二平台出现时启用;
│   │     __init__.py          选择器范式见 sdpa 三平台实证）
│   ├── auto_dispatch.py       智能路由（可选: 大 shape 截流原生——
│   │                          sdpa e2e 实证生产链 0.99x 原生）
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
│   └── bench_perf.py          性能测试（短采样 + 同步）
├── manifest.yaml        算子级登记，含公共契约与平台清单
└── reports/
    ├── development.md、accuracy.md、performance.md、test-report.md、e2e.md  跨平台横表
    └── <family>/<profile>/
        ├── README.md、manifest.yaml      环境入口和带来源的摘要
        ├── evidence.md                   证据与交付登记指南
        ├── development.md、accuracy.md、performance.md
        ├── test-report.md、e2e.md        三层测试与消费者验证
        └── evidence/                     新增实测原件
```

可参考 [softmax-fullstack](../../examples/softmax-fullstack/) 的测试方法。
新交付目录按上面的结构组织，每个软件栈独立记录。

### 开发顺序

1. **先写 `reference.py`**——语义没定清楚之前不要写 kernel
2. 补 `goldendata/inputs_spec.yaml` 并
   `python3 script/gen_golden.py --device cpu`——黄金先行，任何实现
   出来就有判卷标准
3. 实现三级 kernel 中需要的级别，
   `python3 test/kernel_level.py <profile>` 全绿（该脚本接收位置参数）；
   三层就绪后 `python3 example.py <profile>` 一键跑完
4. 用 `python3 script/check_accuracy.py --impl <级别> --device <torch-device>` 对拍黄金。
   此处设备名按 PyTorch 填写，如 `cuda:0`、`npu:0`。环境名只传给接收 profile 的命令。
5. 选路线（`register.py` 三选一）后，先用本算子目录的
   `python3 example.py <profile>` 运行三层一键编排。
   `test/op_level.py` 和 `test/framework_level.py` 通过 `run(profile)` 被
   `example.py` 加载，没有独立 CLI。仓库根目录 `run.py` 只运行中央
   route 教学矩阵，不会自动发现 `ops/<新算子>/test/*`；若要纳入中央矩阵，
   还需显式接入对应 route dispatcher/registry。
6. `script/bench_perf.py` 看性能；把 `example.py` 的 `perf_cases` 登记
   进 `common/perf_registry.py`，进回归门禁
7. 填写环境五分册与 manifest，在仓库根目录运行 `python3 scripts/build_ops_index.py`，
   核对算子首页、交付总表和各个证据链接。

### 设计参考（相关工作）

| 来源 | 借鉴点 |
|---|---|
| KernelBench | 声明式 problem 规格（shape/dtype 显式）→ `inputs_spec.yaml` |
| ONNX Runtime test-data | 输入/期望作为数据目录 + 哈希索引 → `goldendata/` |
| CUTLASS | 测试 harness 与数据分离 → `test/` 与 `goldendata/` 分开 |
| FlagGems | pytest 风格多 shape×dtype 精度断言 → `check_accuracy.py` |
| 本库实测 | #11 device 上下文 / #15 尾块与 autotune 两条硬约束内置 |

### 按运行栈复核的已知实现限制

1. Triton 启动按平台要求选择 device 上下文，并验证多设备行为，历史问题见 [#11](../../docs/known-issues.md)。
2. 尾块归约必须有边界测试，历史栈曾出现 masked load 归约异常，使用 pad 或两阶段规避前须记录当前版本的复现，见 [#15](../../docs/known-issues.md)。
3. autotune 的候选参数必须受当前后端支持，历史栈曾选择非法 num_warps。是否启用依据当前环境验证，不能推广为所有平台的禁用要求。


### 多平台实现与注册

1. **包化**（`__init__.py`）: 多算子同进程时顶层名 register/kernel
   互相遮蔽——包态 `from ops.<算子名> import register_a1` 根治;
   单算子脚本模式不变（实证: sdpa/reports/e2e_mini_llm.md 三缺陷）
2. **平台分发**（register.py）使用 `register_a1(dispatch_key, counter, impl, platform)`。注册键由当前 profile 与运行模式决定。昇腾既有实测覆盖 AutogradPrivateUse1 和 PrivateUse1 双键，分别核对 grad、no_grad 与 inference_mode 命中，不能沿用“基键永不命中”的旧结论。
3. **backends/ 选择器**: 第二平台出现且平台绑定清单结构性分叉时
   启用（范式: sdpa 三平台 kernel/backends/）; 单平台保持
   triton_level.py 顶层实现
4. **智能路由**（可选 auto_dispatch.py）: 大 shape 截流原生——
   生产链端到端 0.99x 原生（sdpa e2e 实证）; 须注意 aten 注册内
   转发原生会无限递归, 用函数层 patch（sdpa 教训）

参考样例: [ops/sdpa](../../ops/sdpa/)（三平台 + 路由 + e2e）·
[ops/embedding](../../ops/embedding/)（三平台 + 委托模式 + facade）。

### 交付自查清单（合并前逐项打勾）

- [ ] 核心八件: README / REPORT / `__init__.py`（包化入口） /
      reference / register / example / kernel/ / test/
- [ ] 三层测试: test/{kernel,op,framework}_level.py 全绿
- [ ] 性能对照使用同环境可用基线。原生不可用时保留失败记录并说明替代对照
- [ ] 已完成开发、精度、性能、测试和消费者五分册，摘要有同一环境的可追溯来源
- [ ] 黄金: goldendata/ + script/check_accuracy.py 全过
- [ ] 算子目录由 profile manifest 与算子 manifest 登记并生成 `ops/catalog.yaml`，且
      `python3 scripts/build_ops_index.py --check` 通过
- [ ] CI `ops-packaging` 已通过 CPU 包导入检查。涉及昇腾同进程注册时，
      在仓库根目录运行 `python3 ops/test_packaging.py`，核对
      [NPU 双算子回归结果](../../docs/operator-catalog.md#ascend-packaging)。
- [ ] 多平台时已更新 PLATFORM.md 绑定清单和 MERGE.md 兼容性记录
- [ ] 提交记录准确体现实际贡献者，不复制模板中的个人署名。
