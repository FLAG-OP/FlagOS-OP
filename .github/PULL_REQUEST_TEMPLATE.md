<!--
PR 自查清单（2026-10-07 审计后新增——详见 templates/operator/README「交付自查清单」）
提交前逐项确认（新算子全项；平台扩展/修复按相关项）:
-->
## 自查

- [ ] 核心八件齐全: README / REPORT / `__init__.py`（包化入口） / reference / register / example / kernel/ / test/
- [ ] 三层测试绿: test/{kernel,op,framework}_level.py
- [ ] 性能对照: script/bench_perf.py（native 参照）+ reports/ 更新
- [ ] 黄金绿: goldendata/ + script/check_accuracy.py
- [ ] CI `ops-packaging` 已通过 CPU 包导入检查。涉及昇腾同进程注册时，已附 `python3 ops/test_packaging.py` 的 NPU 命中和误差日志。
- [ ] 多平台变更时: PLATFORM.md / MERGE.md 已同步
- [ ] 在对应 `reports/<family>/<profile>/manifest.yaml` 维护证据，已核对消费者、基线、实际命中、输出与边界。
- [ ] 已执行 `python3 scripts/build_ops_index.py --check` 和 `python3 scripts/evidence_check.py`，目录、表格和原始证据一致。
- [ ] 变更安装范围时，附候选 wheel 的哈希、设备和软件版本、安装自测 JSON，标明是否完成审阅。
- [ ] 提交记录和署名与实际贡献者一致，未复制模板中的个人署名。

## 说明

<!-- 问题→思路→怎么用（或改动摘要）-->
