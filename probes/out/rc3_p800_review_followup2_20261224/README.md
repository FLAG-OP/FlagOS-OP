# RC3 P800 第三轮跟进证据（复审 2/3/4 项，2026-12-24）

管理方复审（[#88 评论](https://github.com/FLAG-OP/FlagOS-OP/issues/88#issuecomment-8017583063)）
第 2（Linear 边界）、3（SpMM 兼容方案完整验证）、4（nonzero 719 复现/修复）项的配套证据。
本轮在一次性 venv（`flag-gems==5.0.0` + 系统 torch_xmlir `1.0.0.1`）近似 5.0 栈执行，
物理 XPU0/XPU2（`CUDA_VISIBLE_DEVICES` 注明于各文件）；正式验收环境仍由管理方统一构建。

## 文件

| 文件 | 内容 |
|---|---|
| `spmm-worker-four-modes.json` | PR #108 候选包（wheel `5db50fb4…`）的 spmm 单入口四模式 worker 核对：baseline/only/context/spawn 全 passed，hits=6，context 退出后行为恢复（`verify_installed.py` 自带 worker，atol=5e-4 对照稠密参考） |
| `spmm-numeric-fp32-vs-fp64.log` | 同 wheel 的精细数值对照：设备 fp32 注入链 vs CPU fp64 参考，out 9.8e-7 / loss 1.1e-6 / dvalues 2.5e-5 / drhs 6.6e-6，hits=1 |
| `installed-summary-kitC-9of37.json` | 该候选包正式五步 installed 步的 37 项全景（9/37：baseline + only 8；context/spawn 被 linear 首错连带；all 死于 copy_ 回退），`cleanup=restored` |
| `nonzero-repro-matrix.md` | 复审第 4 项：nonzero 719 最小复现（5 行、100%）与启动参数对照矩阵（`is_use_mask_zero=True`→崩 / `False`→静默错值） |
| `flaggems-5.0.0-kunlunxin-nonzero-exclude.diff` | 上游修复 **v2**：`enable_configs.yaml` 排除 `nonzero` + `resolve_user_setting` 修复（`arch_name` UnboundLocalError、`unused=None` 时也读 vendor 默认 yaml）——使验收 worker 的无参 `flag_gems.enable()` 原样生效 |
| `all-mode-worker-after-upstream-fixes.json` | copy_ + nonzero v2 修复后的 all 模式 worker：embedding 单入口 passed（hits=6，此前死于 invalid device function）、spmm 单入口 passed（hits=6）、全 9 入口不再在第一入口中止（linear 首错为剩余已知边界） |
| `nonzero-excluded-plain-enable.log` | 无参 `enable()` 下 nonzero 走 native（match=True）、index 反向梯度逐位一致 |
| `copy-nonzero-embedding-fullchain-v2.log` | v2 修复组合的 embedding 全链（前向+反向，grad err 1.1e-5） |
| `integrity-checks.json` | 第三阶段验收要素复验：错误 SHA 拒绝（篡改 1 字节 → sha256 不匹配）、wheel 元数据与 manifest 版本一致（0.17.0rc3）、disabled（clean-environment rc=0）、cleanup=restored |
| `nonzero-excluded-fullchain.log` | 修复验证：`enable(unused=["nonzero"])` 后 torch.nonzero 走 native（match=True）、index 反向梯度逐位一致（err 0.0） |
| `copy-nonzero-embedding-fullchain.log` | all 模式链条验证：copy_ 补丁（见 #101）+ nonzero 排除后 embedding 前向+反向全过（grad err 1.1e-5） |

| `copy-nonzero-env-record.md` | copy_/nonzero 的实际环境版本（flag_gems 5.0.0）、补丁来源（#101/#109 归档 diff 的具体文件与行）、启用前后差异对照表、采用路径 |
| `source-timeout-diagnosis.md` | source 步逐 case 超时诊断：劣化测量表（8 s/case → >1154 s/case）、逐 case 正面样本（source-recheck 三条转正）、全量覆盖路径 |

## 环境说明（重要）

- 本节点容器 12-22/12-23 两次重建，`p800-kunlunxin-gems5` 环境锁不再满足（flag_gems/vllm/vllm_fl/transformers）。
  精确锁环境（含 4.2 的 `kunlunxin-p800-operator-runtime-v2`）仍需管理方提供。
- `nonzero` 相关验证的 FlagGems 副本为 site-packages 内临时补丁，仅用于验证结论；
  正式修复以 `flaggems-5.0.0-kunlunxin-nonzero-exclude.diff` 为准，待上游采纳。
