# GELU 多平台合并记录

> wt-2026-12-04-fix · wt <liyanze1560495@hotmail.com>

本次以最新 `upstream/main` 的 thead-ppu GELU 为基线，增加 Kunlunxin
P800 平台，不覆盖已有实现、报告和 C2 证据。

1. 平台识别：`_profile.py` 增加 P800/FlagGems 5.0 profile。
2. 后端隔离：thead 保持 `kernel/triton_level.py`；P800 新增
   `kernel/kunlunxin.py`。
3. 注册分流：`register.py` 按显式 platform 选择后端；thead 的
   AutogradCUDA/C2 逻辑保持不变，P800 使用 CUDA forward。
4. 三层测试：公共入口按 vendor 分流；P800 运行 148 项 kernel、
   14 次 op 拦截与 6 组合 C1，thead 原入口不变。
5. 黄金与性能：公共脚本新增 `--platform kunlunxin`；P800 原始 360
   项黄金与 72 项性能证据归档，thead 既有 JSON 不改写。
6. 文档登记：README、REPORT、PLATFORM、四份 reports 与 catalog 同步。
7. 回归门禁：仓库 unit、全算子包态导入、`evidence_check.py`、
   `build_ops_index.py --check` 和 Python 语法检查执行后方可提交。
   `ops/test_packaging.py` 的 NPU 端到端段需在含 `torch_npu` 的昇腾环境
   运行；P800 镜像缺该依赖，本次以 24 个算子包态导入扫描覆盖通用部分。

平台等级保持独立：thead-ppu 为 C2；Kunlunxin P800 为 forward C1。
