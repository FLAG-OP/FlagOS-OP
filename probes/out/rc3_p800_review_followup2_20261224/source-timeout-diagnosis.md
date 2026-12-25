# source 步逐 case 超时诊断（2026-12-24/25，本容器资源劣化记录）

## 结论

`run.py source`（27 case）在测试节点容器上无法在合理时间内完成全量：
case 速率从 2026-12-24 上午（kit C，`224 s` 全量完成，27/27 case JSON 落盘）
劣化到约 **20 分钟/ case**（kit S：`3932 s` 仅 7 case 后被终止；kit F：
`1154 s` 内 0 case 完成后主动终止）。逐 case 诊断与正面样本如下，
**全量可复核结果需管理方统一环境执行**。

## 劣化测量（同代码、同官方脚本）

| 运行 | 时间 | 进度 | 速率 |
|---|---|---|---|
| kit C source | 12-24 10:49 | 27/27，`224 s` 完成 | ~8 s/case |
| kit S source | 12-24 18:36 | 7/27，`3932 s` 被终止 | ~560 s/case |
| kit F source | 12-24 23:33 | 0/27，`1154 s` 主动终止 | >1154 s/case |
| all 全 9 入口 worker | 12-24 | `420 s`/`1200 s` 两次超时 | —（kit C 同 worker 可完成） |
| installed baseline worker | 12-25 | 4 次尝试 3 次超时（180 s 上限），1 次完整 | 同 worker 手动直跑 **8.0 s** passed |

系统层面：load <2、内存充足（1.4 TB available）、无活跃竞争进程、
XPU2 手动探针健康（baseline worker 手动直跑 8.0 s 通过）——排除
CPU/内存竞争与卡选择问题；劣化表现为**子进程内设备调度的间歇性
长延迟**，根因需节点管理员排查（本容器 12-22/12-23 两次重建）。

## 逐 case 正面样本（同步 #96/#97 后，物理 XPU2）

原 RC3 source 失败的 3 个 case 在修复后逐脚本复核全部转正
（`source-recheck/` 目录，每次运行 rc=0、ok=True）：

- case-057 `ops/layer_norm/test/kernel_level.py p800-kunlunxin`
- case-060 `ops/native_layer_norm/test/kernel_level.py p800-kunlunxin`
- case-074 `ops/spmm/test/framework_level.py p800-kunlunxin`

其余 24 case 在同步前后代码无差异（#96/#97 仅触及上述两个 op），
kit C 的 27 case JSON 提供了它们在健康环境下的可复核基线。

## 全量覆盖路径

管理方统一环境（或节点恢复后）重跑 `run.py source p800-kunlunxin-gems5`
即可获得全量 27 case；候选与脚本均未修改，无平台侧前置项。
