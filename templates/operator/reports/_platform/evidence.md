# {{operator}} · {{profile}} 证据维护与交付登记

## 维护入口与分工

本目录属于 {{family}} / {{profile}}，以 [manifest.yaml](manifest.yaml) 维护 implementation、evidence 与 summary，以 [环境首页](README.md) 汇总范围、版本和缺项，五分册分别维护具体协议与结果。

公共横表与自动摘要由生成器维护，profile-report 标记块内会更新，手写正文放在块外。完整命令和实验解释写入分册，关键数值及其来源写入 summary，旧公共分册仅作为历史参考。

## 状态与证据等级

| 项目 | 记录方式 | 解释 |
|---|---|---|
| 开发中 | `delivery_status: in-development` | 未登记交付，不填写虚构证据 |
| 未执行 | 报告状态 | 没有运行记录 |
| 通过 / 失败 / 跳过 | 报告状态与原始记录 | 跳过说明原因，不计为通过 |
| 不适用 | 报告状态与依据 | 任务或语义不需要该检查 |
| C0 | evidence.level | 契约、黄金或直调范围 |
| C1 | evidence.level | 最小消费者或等价消费方实际调用与对照 |
| C2 | evidence.level | 真实引擎在声明窗口实际消费目标实现并有输出对照 |
| C2-routing-boundary | evidence.level | 引擎对照可运行，目标调用存在已记录的路由边界 |
| 采集后待审阅 | evidence.status，按仓库词表填写 | 材料到齐，不代表管理方已验收 |
| 随包发布 | 独立发布审批清单 | 已完成安装验证，不能由等级推断 |

原始实验判定、证据等级和管理方审阅分别填写，占位文字、文件存在或命令退出不能代替实验结论。

## 来源清单

| 材料 | 适用 profile | 路径 | 定位或字段 | 采集版本与日期 | 用途 |
|---|---|---|---|---|---|
| 待填写 | {{profile}} | 仓库根相对路径，待填写 | 章节、JSON case 或日志行，待填写 | 未登记 | 验收 / 背景，待选择 |

新增原件优先放在本目录的 `evidence/` 下，也可引用既有材料的明确本环境记录。不能借用其他硬件、同 family 的另一 profile 或未核实的历史版本。仓库根路径使用行内代码，分册间使用同级链接。

原始 JSON 与日志保留原值，勘误单独注明原文件、哈希、依据和范围。缺路径、缺版本或范围不明的记录先列为缺项。

## manifest 摘要

每个 summary 分项填写 value，数值或通过结论须带 source。来源 profile 与本文件一致，path 从仓库根开始。以下仅展示字段形式，不能作为实测提交。

```yaml
summary:
  accuracy:
    value: "待填写实际 dtype、shape、方向、误差、容差及结论"
    source:
      profile: "{{profile}}"
      path: "ops/{{operator}}/reports/{{family}}/{{profile}}/accuracy.md"
      locator: "待填写实际章节、case 或原始记录字段"
```

未核实项目保留“未登记”并省略 source。不要引用 manifest 自身作为实验依据，也不要把自动摘要作为自身结论的唯一来源，应定位到手写记录或原始数据。

## 登记交付

1. 完成实际需要的三层检查、黄金、精度、性能和消费者材料。不适用项解释原因，失败与缺项保留。
2. 在本环境 manifest 填写真实 implementation、evidence 和带来源 summary。消费者等级补 basis，C2 类补 report。原始状态词按仓库规范填写，移除开发中标记前确认本次登记范围成立。
3. 在算子 manifest 的 platforms 中登记本环境。新算子补公共契约与分组，删除算子级开发中标记，并加入 `configs/operator_catalog.yaml` 的 operator_order。新增分组同时补标题、kind、rank 与说明。
4. 从仓库根运行下列命令，再按仓库审阅流程提交。生成检查只验证结构一致，硬件结论须有对应记录支持。

```bash
python3 scripts/check_operator_docs.py --operator {{operator}} --profile {{profile}}
python3 scripts/build_ops_index.py
python3 scripts/build_ops_index.py --check
python3 scripts/evidence_check.py
```

安装验收与发布批准单独记录，不自行修改审批清单表示通过。完整训练、模型效果和双卡不作为本范本新增的通用要求。
