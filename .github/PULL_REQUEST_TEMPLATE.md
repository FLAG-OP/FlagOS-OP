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
- [ ] 证据等级同步: `ops/catalog.yaml` `evidence` 已回填（逐 profile 填写；C1 需目标实现消费与输出对拍，文件存在不构成证据；C2 需真实引擎命中、`evidence_basis` + `evidence_paths` 及逐 profile 的合格 `report`，真实引擎双跑输出可比且测得默认路由未命中才记 C2-routing-boundary，未验证不能这样标注；详见 [目录维护指南](../docs/operator-catalog.md)）；`python3 scripts/evidence_check.py` 通过
- [ ] 署名与实际贡献者一致，复用或迁移的实现已注明来源

## 说明

<!-- 问题→思路→怎么用（或改动摘要）-->
