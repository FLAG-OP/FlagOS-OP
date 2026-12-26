# FlagOS-OP

FlagOS-OP 提供跨硬件算子实现、开发模板与 FlagGems 安装集成。按使用场景选择入口。

| 目标 | 入口 |
|---|---|
| 查看 225 个算子的六平台进展 | [交付总表](ops/README.md) · [在研任务](ops/TRACKING.md) |
| 查主线实现与分平台证据 | [实现索引](ops/IMPLEMENTATIONS.md) · [验收标准](docs/acceptance.md) |
| 安装并验证候选包 | [安装指南](INSTALL.md) · [版本与范围](docs/release.md) |
| 开发算子或增加平台 | [开发模板](templates/operator/README.md) · [贡献流程](CONTRIBUTING.md) |
| 用 LLM 整理交付文档 | [文档构建 Skill](templates/operator/skills/flagos-op-docs/SKILL.md) · [分环境缺项](ops/DOCUMENTATION.md) |

## 安装候选版

当前 [`0.17.0rc4`](https://github.com/FLAG-OP/FlagOS-OP/releases/tag/v0.17.0rc4) 用于平台自测。请在已有对应 PyTorch、FlagGems 和厂商驱动的隔离环境中，进入离线安装包（qualification.zip）解压目录执行。该版本仍是预发布候选，三平台正式验收完成前不会作为稳定版发布。

```bash
python3 -m pip install --no-index --no-deps ./flagos_op-0.17.0rc4-py3-none-any.whl
```

业务代码继续使用 `flag_gems.enable()`、`only_enable()` 或 `use_gems()`。
只有版本和硬件匹配时才提供候选实现。现有源码的端到端结果与安装包验收分别记录。
请按[平台自测步骤](docs/release.md)回传报告。昆仑芯双环境的交接包命令见 [#88](https://github.com/FLAG-OP/FlagOS-OP/issues/88)。

## 源码开发与验证

整个库围绕一个 3×3 矩阵组织：A1 / A2 / B 三条路线决定算子从哪里
接入，算子库层 / 框架层 / 应用层三个位置决定在哪里验证。芯片差异
全部收在设备 profile 里，测试代码不感知具体硬件。

```
应用层    vLLM · transformers
           └ 验证: framework 应用消费者验证（真实 vLLM 或 mini consumer，按报告标注）
  ↓
框架层    PyTorch + FlagOS dispatch
           ├ 验证: op 验证（注册/分发/拦截）
           └ 路线: A1 torch 算子替换 · A2 FlagOS 融合算子
  ↓
编译层    Triton → 芯片编译栈
           └ 开发: Triton 级（自研设备码）
           └ 旁路: AI 生成源（KernelGen）→ intake 契约验证
  ↓
算子库层  FlagGems · 厂商 kernel
           ├ 验证: kernel 验证（直测+哨兵）
           ├ 路线: B 厂商算子注册
           └ 开发: torch 级 · 硬件级
  ↓
硬件层    XPU · GPU · NPU
           └ 设备: profile 接入
```

| | 算子库层 · kernel 直测 | 框架层 · op 注册/分发 | 应用层 · framework 验证 |
|---|---|---|---|
| **A1** torch 算子替换 | Triton kernel 直测 | aten 注册+拦截 | aten 恒等计数注入 |
| **A2** FlagOS 融合算子 | Triton kernel 直测 | dispatch 注册+策略切换 | vendor 身份注入 |
| **B** 厂商算子注册 | 厂商 kernel 直测 + 哨兵检查 | vendor 注册/选择 | audit vendor 拦截 |

## 开发者快速开始

昆仑芯 P800 用户先按[环境配置](docs/installation.md#kunlunxin)区分 4.2
基线与 5.0 复测栈。5.0 的中央测试入口须显式传 `p800-kunlunxin-gems5`；
独立算子使用本地硬件别名，完整矩阵的已知限制见[复测页](docs/flaggems5-p800-retest.md)。

```bash
DEVICE=<profile名> ./scripts/run_all.sh     # 全矩阵 + 一致性
python3 run.py --route a1 --level kernel    # 单格
python3 run.py --list                       # 查看可用设备
python3 examples/b-fullstack/example.py     # 全链路样例（约 3 分钟）
python3 scripts/new_operator.py --operator my_op --profile thead-ppu
python3 scripts/perf_compare.py --device p800-kunlunxin   # P800 4.2 已有性能基线
python3 scripts/intake_validate.py --validate-only        # AI 生成算子契约
```

## 文档

完整文档在 [docs/](docs/index.md)，建议阅读顺序:

| 顺序 | 文档 | 内容 |
|---|---|---|
| 1 | [安装与 FlagGems 配合使用](docs/installation.md) | 候选 wheel · 源码开发 · 注册边界 |
| 2 | [快速开始](docs/getting-started.md) | 5 分钟跑通第一格 |
| 3 | [软硬件环境版本汇总](docs/environments.md) | 实测硬件 · 系统与软件栈 · 证据边界 |
| 4 | [基座镜像索引](docs/base-images.md) | 六平台协作镜像 · 版本线 · 分发状态 |
| 5 | [体系结构](docs/architecture.md) | 物理栈 · 开发级别 · 路线 · 3×3 矩阵 |
| 6 | [全链路指南](docs/fullstack-guide.md) | 七步流水线 · 每步抽象动作 × 样例映射 |
| 7 | [测试体系](docs/testing.md) | 验证层级 · 黄金 · 漂移 · 一致性 |
| 8 | [性能回归追踪](docs/performance-regression.md) | 结构化记录 · 入库基线 · 双档门禁 |
| 9 | [验收标准](docs/acceptance.md) | 精度/性能口径 · Must/Should 分级 · 重验 runbook |
| 10 | [算子集成指南](docs/integration.md) | 交付路径选择 · FlagGems 贡献 · 分发开销实测 |
| 11 | [AI 生成算子接入](docs/ai-intake.md) | KernelGen/KernelBench 产物 → 三级验证 |
| 12 | [已知问题](docs/known-issues.md) | 19 条实测记录 + 检测方法 |

深入主题: [A1](docs/route-a1-aten.md) / [A2](docs/route-a2-dispatch.md) / [B](docs/route-b-vendor.md) 路线详解 ·
[设备接入](docs/device-profiles.md) · [报告](docs/reporting.md) ·
[性能回归](docs/performance-regression.md) · [AI 生成算子](docs/ai-intake.md) ·
[软硬件环境版本汇总](docs/environments.md) ·
[基座镜像索引](docs/base-images.md) ·
[样例索引](examples/README.md)（15 个可运行样例 + 定位图）

## 仓库分区

| 分区 | 内容 | 何时进入 |
|---|---|---|
| [templates/](templates/) | **算子样板** + 报告模板 | 开发新算子的起点 |
| [ops/](ops/) | **已开发算子**（样板同构，每个算子一个目录） | 开发完成、验证全绿后进入 |
| [configs/](configs/) | 设备 profile · 实测环境锁 · 基座镜像索引 | 接入新平台、核对版本与协作镜像 |
| [routes/](routes/) + [tests/](tests/) | 三路线正式实现 + 3×3 矩阵测试 | 实现稳定后合入 |
| [examples/](examples/) | 15 个教学样例（按路线×层级定位） | 学习与对照 |
| [intake/](intake/) + [perf/](perf/) | AI 生成算子通道 + 性能基线 | 自动化环节 |
| [docs/](docs/) + [reports/examples/](reports/examples/) | 文档 + 示例报告 | 全程参考 |

## 许可

[Apache-2.0](LICENSE) · [贡献指南](CONTRIBUTING.md) · [更新日志](CHANGELOG.md)
