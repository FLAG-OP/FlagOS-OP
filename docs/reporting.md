# 报告与环境快照

[← 返回文档中心](index.md)

> 开发完成后，用这一页的工具收尾：报告模板规定章节结构，环境快照
> 自动采集软硬件信息，骨架生成器把两者合成半成品报告，你只需补上
> 实现细节和结论。对应[全链路指南](fullstack-guide.md)的第 6 步。

## 组成

| 组件 | 位置 | 用途 |
|---|---|---|
| 开发报告模板 | [templates/op-development-report.md](../templates/op-development-report.md) | 手写完整报告的骨架（7 章+附录） |
| 测试报告模板 | [templates/op-test-report.md](../templates/op-test-report.md) | 聚焦验证结果（范围/精度/性能/风险） |
| 算子总报告 + 分册 | [templates/operator/](../templates/operator/REPORT.md) | 单算子一页看全（REPORT.md + reports/ 精度·性能分册） |
| 环境快照 | `scripts/env_snapshot.py` | 自动收集环境配置章节 |
| 环境版本汇总 | [软硬件环境版本汇总](environments.md) | 查看已登记实测环境与证据入口 |
| 骨架生成器 | `scripts/gen_report_scaffold.py` | 一键生成半自动报告 |
| 性能基线 | `scripts/perf_run.py` / `scripts/perf_compare.py` | 报告第 5 章可引用的回归数据（[性能回归追踪](performance-regression.md)） |

当前规范以 `templates/operator/` 为算子目录唯一模板。根目录下两个 `op-*.md`
模板用于兼容旧报告，不再作为新算子目录的第二套结构。

新算子在 `REPORT.md` 汇总各 profile 的交付范围，链接 `reports/` 中的开发、测试、
精度和性能报告。已有算子增加平台时，在原目录补充该平台的命令、结果和适用边界。
填写示例见[样例报告](../reports/examples/README.md)。

### 应用证据和状态

逐 profile 记录消费者类型、框架或引擎版本、commit、日期、命中阶段与输出对拍。
C1 对应最小消费者。C2 对应真实引擎业务阶段命中。真实引擎已测而默认路由绕开目标算子时，
登记 C2-routing-boundary 并附运行记录。直接调用的证据记为 C0。见[等级定义](testing.md#framework)。

状态统一使用：

- `PASS`：声明的范围和证据均已完成；
- `PARTIAL`：部分层级、平台或消费者已完成；
- `TODO`：存在占位内容，不能作为交付证据；
- `VOID`：数据因环境或协议问题作废，必须注明复测条件；
- `BLOCKED`：依赖环境缺失，明确阻塞原因。

“历史”不是状态值，而是范围限定词。写作“历史记录 / historical snapshot”
时，仍必须使用上述五个状态之一标注该记录自身的完成状态；历史记录不替代
当前基线或支持矩阵。

<a id="scaffold"></a>
## 一键生成报告骨架

```bash
python3 scripts/gen_report_scaffold.py --op gelu --route a1 --device thead-ppu
# 产出 reports/gelu_thead-ppu_report.md
```

自动填充:
- [环境配置](#env)整章（硬件 smi / 软件栈版本 / profile 全文 / 关键环境变量）
- 9 格矩阵中该路线 3 层的验证状态与耗时（读 `results/`）。这些结果按路线和 profile 保存。
  给某个算子定级前，须核对其运行记录中的目标实现、实际消费者和输出。

`[手填]` 占位部分: 算子定义 / 实现说明 / 各层明细结论 / 性能数据 /
风险清单 / 结论。

<a id="env"></a>
## 单独收集环境快照

```bash
python3 scripts/env_snapshot.py --device <profile>            # 打印
python3 scripts/env_snapshot.py --device <profile> --out env.md
```

采集内容: OS/内核 · 设备 smi 输出（按 profile vendor 选工具） ·
Python/PyTorch/vLLM/FlagGems/vllm-plugin-FL/Triton/transformers 版本 ·
[设备 profile](device-profiles.md) 全文 · 关键环境变量
（CUDA_VISIBLE_DEVICES / VLLM_FL_* 等）。

无法自动采集的项（拓扑映射、厂商库版本、容器限制）标注 `[手填]`。

## 报告章节结构

```
1. 环境配置        ← 自动（本页工具）
2. 算子定义        语义 · PyTorch 参考实现 · 接口 · 数值规格
3. 实现说明        路线选择理由 · kernel 要点 · 注册与分发
4. 验证结果        ← 状态自动填; 明细手填（3 层 + 一致性 + 黄金）
5. 性能            本实现 vs 参考 vs 厂商原实现
6. 已知问题与风险
7. 结论与后续
附录               复现命令 · 产物路径
```

## 与全链路开发的关系

生成器写入仓库根目录的 `reports/`，生成草稿由 Git 忽略。交付时把核实的结论和证据
写入对应的 `ops/<算子>/REPORT.md` 与 `ops/<算子>/reports/` 并提交。
见[全链路指南](fullstack-guide.md)第 6 步。

---

**下一步**: [已知问题](known-issues.md)——报告第 6 章"风险清单"
可直接引用的问题库与检测方法。
