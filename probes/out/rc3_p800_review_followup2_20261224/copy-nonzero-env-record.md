# copy_ / nonzero 环境依赖记录（实际版本、补丁来源、启用前后差异）

复审要求（#88）："记录 copy_/nonzero 的实际环境版本、补丁来源和启用前后差异，
不能把临时环境补丁当成候选 wheel 内容。"本文件按此口径登记。

## 1. 实际环境版本

| 组件 | 版本 | 来源 |
|---|---|---|
| flag_gems | `5.0.0`（py3-none-any wheel） | `configs/env/p800-kunlunxin-gems5.lock.yaml` 环境锁指定；本地副本 `<workdir>/wheels/flag_gems-5.0.0-py3-none-any.whl` |
| torch（XMLIR 栈） | `2.9.0+cu129`（torch_xmlir `1.0.0.1`） | 同上环境锁 |
| 候选 wheel（flagos_op） | `0d2bc6905b87a7a03a81117db7ba6d1dd9e1309f4fd7124044823f37581546b2` | 源码 `8d4e05d24b427046c5a37847385afbcbf80bf44b` 官方脚本构建（见 integrity-checks-final.json） |

**候选 wheel 不包含任何 FlagGems 代码**：以下补丁全部是环境侧（site-packages）
的临时改动，仅用于诊断与验证"采纳后可行"，不随候选分发。

## 2. 补丁来源与内容

### 2.1 copy_（非连续源回退修复）

- 被改文件：`flag_gems/runtime/backend/_kunlunxin/ops/copy.py`
- 改动：`_can_use_triton()` 删除 `if not src.is_contiguous(): return False`
  （两行），非连续源不再回退到 stock CUDA 组合实现（该实现在本栈报
  `invalid device function`），交给 Triton 拷贝 kernel。
- 首次交付：[#101](https://github.com/FLAG-OP/FlagOS-OP/pull/101)
  `item4-full-enable/diffs/flaggems-5.0.0-kunlunxin-copy-fix.diff`。

### 2.2 nonzero（注册层排除，v2）

- 新增文件：`flag_gems/runtime/backend/_kunlunxin/enable_configs.yaml`
  （`exclude: [nonzero]`，native `aten::nonzero` 在本栈数值正确）。
- 被改文件：`flag_gems/runtime/config.py` 的 `resolve_user_setting()`——
  修复 `arch_name` 未赋值的 `UnboundLocalError`（5.0.0 在无 arch 后端
  `enable(unused="default")` 必崩），并使 `unused=None`（验收 worker 的
  无参 `flag_gems.enable()`）也读取 vendor 默认 yaml。
- 首次交付：[#109](https://github.com/FLAG-OP/FlagOS-OP/pull/109) 归档
  `flaggems-5.0.0-kunlunxin-nonzero-exclude.diff`（v2）。
- 语义说明：`is_use_mask_zero=True`（厂商扩展）触发 XPU 719 崩溃，翻成
  `False` 则 masked scatter store 静默错值——因此**不修改 kernel 参数**，
  而是在注册层排除，让 native 接管（对照矩阵见 nonzero-repro-matrix.md）。

## 3. 启用前后差异（同一环境、同一输入）

| 场景 | 补丁前（厂商原样 5.0.0） | 补丁后（copy_ + nonzero v2） |
|---|---|---|
| `w.t().contiguous()`（全量 enable） | `invalid device function` | OK（checksum 一致） |
| `torch.nonzero(bool)` 注入态 | 100% XPU 719 崩溃（n=4096 起全尺寸） | native 接管，对参考 match=True |
| index/embedding 反向链 | FlagGems index 内部 `Tensor.nonzero()` 分发到坏 kernel → 719 | 梯度与 CPU 参考逐位一致（err 0.0） |
| embedding 前向+反向全链 | 第一阻断（copy_）→ 修复后死于 nonzero 719 | 全链通过，grad max err 1.1e-5 |
| all 模式 worker（9 入口） | 第一入口 embedding 即中止 | 推进到 linear 首错（known-issues #27），embedding/spmm 单入口 all passed |

数据文件：`nonzero-repro-matrix.md`、`all-mode-worker-after-upstream-fixes.json`、
`copy-nonzero-embedding-fullchain-v2.log`、`nonzero-excluded-plain-enable.log`（同目录）。

## 4. 采用路径（供管理方/上游决策）

两个 diff 面向 FlagGems 上游（昆仑芯后端）。采纳后环境镜像更新
`flag_gems` 即可移除本机临时补丁；未采纳前，正式 37/37 中 all 组的
copy_/nonzero 阻断将保持（候选 wheel 侧无进一步动作空间）。
