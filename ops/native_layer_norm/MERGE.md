# 多平台合并流程（MERGE）— native_layer_norm

> 新平台实现合入本目录的固定流程。范式实证: thead-ppu（PR for #55, 首平台）
> → p800-kunlunxin（PR for #64）。核心原则: **黄金/测试/注册链复用, 只写
> kernel 本体**（`kernel/platform.py` 中性 facade 路由）。

## 七步流程（p800-kunlunxin 实际执行记录）

1. **黄金复用**: `goldendata/` 平台无关（CPU 生成）, 新平台跑
   `script/check_accuracy.py --profile p800-kunlunxin`——不过黄金不谈合并
2. **kernel 本体**: `kernel/p800_kunlunxin.py`（native 委托, 后端键 CUDA
   redispatch; 前置取证见 probes/p800_dense_sparse_report.md）
3. **facade**: `kernel/platform.py`——`PLATFORM_MODULES` 映射 + 中性 API
   （thead_ppu 加中性别名, 行为不变）
4. **register 选择器**: `_BACKENDS` 加一行 + AutogradCUDA/CUDA 双候选按
   **栈身份**路由（torch_xmlir 可导入 → p800; 设备名含 PPU → thead;
   进程级缓存）
5. **_profile 探测链**: `_profile.py` 加 p800 分支（默认 `cuda:1`, 环境变量
   可覆盖; 自动探测链 mlu → xmlir → PPU → npu → cpu）
6. **三层验证**: `python3 example.py p800-kunlunxin` 一键 +
   `script/check_accuracy.py --impl native --profile p800-kunlunxin`
7. **文档同步**: README / REPORT 平台列、reports/ 增量、本文件与
   PLATFORM.md p800 节、catalog.yaml、env lock

## 验证矩阵终态（两平台）

| 层 | 命令 | 结果 |
|---|---|---|
| 三层（thead-ppu） | `python3 example.py thead-ppu` | PR for #55 已交付（ppu 侧记录） |
| 三层（p800-kunlunxin） | `python3 example.py p800-kunlunxin` | ✅ 三层全绿（2026-11-30, 物理 XPU2） |
| 黄金（p800） | `script/check_accuracy.py --impl native --profile p800-kunlunxin` | ✅ 见 reports/accuracy.md |
| 包化共存 | `python3 ops/test_packaging.py` | 见 reports/test-report.md（容器 torch_npu 缺项为在册环境限制） |

## 合并冲突解决范式

- 文档冲突: 双方内容**并列**（PLATFORM.md 按平台分节）, 不删任何一方
- 代码冲突: 统一采 **platform facade** 新范式
- rebase 后必须: 本机全链回归 + `ops/test_packaging.py`（多算子同进程）
  双绿才可合并
