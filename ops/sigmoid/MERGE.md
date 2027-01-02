# sigmoid 多平台开发与合并流程

<!-- wt-2027-01-02-fix; wt <liyanze1560495@hotmail.com> -->

1. 同步主线，在独立平台分支开发；保持已有 P800 验收材料与状态。
2. 复用 reference、输入规格及 CPU 黄金，不降低容差或将回退冒充候选命中。
3. 新增独立 backend 和有设备依据的选择逻辑；记录特殊边界及运行时依赖。
4. 明确 profile、逻辑/物理设备、双 dispatch key 和推理范围，拒绝误选运行时。
5. 先验证故障最小用例，再通过原始三层入口、候选全部黄金和相关 CPU 回归。
6. 完成 shape×dtype×实现性能矩阵；C2 必须用当前代码重跑、保留阶段/PID/run ID
   原始证据。源码未提交时同时记录基点 HEAD、dirty 与文件哈希。
7. 更新 README、REPORT、四份分册、scope、PLATFORM、catalog 和生成索引；运行
   evidence、包化、语法和链接检查。中央性能 NEW 不能标为已通过回归基线。

当前 PPU 分支基点 `0f81ac341e83be63295580c37a10e1206fcef85d`，未 commit/push。
本轮 [结果与限制](reports/ppu-20270102.md) 均对应未提交工作树；P800 硬件未在本轮复测。
提交前由维护者复核兼容补丁、平台证据和性能边界；本轮没有自行发布或合并。
