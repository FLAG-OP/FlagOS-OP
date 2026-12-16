# 候选范围与安装验收

[候选清单](../../docs/release.md)和 wheel 的 `flagos_op/manifest.json` 由同一份
[candidates.yaml](candidates.yaml) 生成。环境版本来自 `configs/env/<profile>.lock.yaml`。
请在已有运行时上测试，保持驱动、框架和算子包版本可追溯。

## 增加候选

1. 先在 `ops/<op>/reports/<family>/<profile>/manifest.yaml` 登记对应的源码证据。
   草稿、待审阅和 C0 记录不能作为候选依据。C2-routing-boundary 必须通过源码审阅，
   并在 `direct_evidence` 中提供同一算子真机直调记录，保留原等级。
2. 在候选配置内声明 ATen 入口、相对依赖和使用范围。每个 profile 指定实现模块及注册策略。
   `device` 沿用宿主键，`autograd` 只登记对应的反向键，`paired` 同时登记设备键和反向键。
   只有实现包含匹配的反向语义时才使用后两者。新增设备还需提供厂商、设备类型和型号字符串。
   `overrides` 用于同一算子在不同设备上的重载和适用范围。`evidence` 可将本厂商其他
   环境的源码记录关联到目标环境，必须注明差异，并在目标环境重新实测。
   两套框架和设备标识相同的环境共用安装匹配项，原有证据分别保留。
3. 核对 `src/flagos_op/adapters.py` 的实际参数、重载与回退规则，并在
   `scripts/verify_installed.py` 提供能验证命中、输入、输出与适用梯度的最小消费者。
4. 在 `exclusions` 中逐条解释只保留源码回归的原因。构建会核对全部已交付环境，
   漏项、重复归属、跨厂商映射和无来源候选均会失败。
5. 运行 `python3 scripts/build_ops_index.py` 和 `python3 scripts/build_candidate.py`，
   按[构建说明](../../docs/release.md)重建 wheel 和自测包。回收同一个 wheel 的实测结果。
   构建环境已安装 Triton 时，可在 `check_wheel_install.py` 增加 `--all-adapters`，
   逐项检查安装后的工厂加载。该检查不代表真机执行。

## 审批和变更

将核准归档的原始 JSON 保存在仓库内，先检查其中的环境路径和日志是否适合共享。
对该版本执行离线包内的 `check_qualification.py`。输出的 `validated` 按环境列出
通过结构和数值核验的结果。缺少环境或有错误时工具退出非零，不会写入审批记录。
管理方仍须独立核对测试来源、真实设备、软件栈、消费者与支持范围。

[approved.json](approved.json) 中的空列表表示没有批准随包发布的组合。
审批时保留 `version`，填写工具输出的 `wheel_sha256` 与 `manifest_sha256`，
逐项写入 `entries`。每项含 `operator`、`profile`、`reviewer` 以及相对仓库根目录的
`report` 路径。每项必须对应相同候选和已通过校验的该环境完整报告。
生成索引时会再次核验身份和报告。改变内核、适配代码、启动钩子或软件版本后需重新测试。
公开预发布另行决定，本流程不创建标签或发布制品。
