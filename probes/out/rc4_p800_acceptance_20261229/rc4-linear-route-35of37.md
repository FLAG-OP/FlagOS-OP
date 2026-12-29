# RC4 + linear 路由伴生：35/37 验收记录（2026-12-29）

候选：PR #121（`feat/p800-linear-natural-route`，分支头 `5d573b51`）构建的
`flagos_op-0.17.0rc5` wheel `5d9f0dcc…`（基线 `b7ca2cad` + linear 路由伴生），
设备物理 XPU0（XPU2 对照复测一致）。

## 结果

installed **35/37 通过**，`cleanup=restored`：

- baseline 通过；only 9/9 全过——**linear 自然 `F.linear`/`nn.Linear` 命中
  hits=6**（伴生 patch + `aten::linear_backward` 复合核生效，前向/梯度对照通过）；
- all/context/spawn 全过——**linear 的自然入口四模式全部通过**；
- 仅 all 组剩余 2 项 failed：`embedding` 与 `spmm`（`_sparse_mm`）——
  **命中正常（hits=6），失败为数值对照**（`Output/gradient mismatch`）。

## 剩余 2 项的定位（A/B 对照，逐位数据）

| 注入模式 | CSR path vs 数学参考 |
|---|---|
| only（只注入 `_sparse_mm`） | **max_err=0（逐位一致）** |
| all（全量注入 + vendor yaml exclude：nonzero、mm/matmul/addmm/bmm/baddbmm） | **max_err=0.142508** |

同一 `_sparse_mm` kernel、同一输入：only 注入下逐位正确，all 全量注入下数值
偏离——差异源于全量注入环境中某个其他算子 kernel 与 CSR SpMM 路径的交互
（非 `_sparse_mm` kernel 本身；mm 家族 exclude 已使 dense 对照路径回到原生
mm 且 `index_put` 对照 0.0）。剩余定位手段：二分 exclude/注入算子集合找出
交互算子（下一步）。

另如实记录：本栈 CPU 张量上 torch_xmlir 的 `F.linear` backward 数值与数学
参考不一致，且 `@`/`matmul` 运算符在 CPU 张量上丢失 autograd 链（vendor
缺陷，单独记录；P800 真机验收走 XPU 路径不受此影响）。

## 对照：11:42 的 installed 运行

- 11:42 首次运行 rc=1（1s）：venv 残留 RC4 wheel 触发 clean-environment 阻断，
  卸载后 11:54 的 251s 运行完整执行（8 case），其 verify 为 9/37（同期对照，
  设备恢复确认：baseline worker 32.7s passed）。
- 13:07 的 35/37 运行：wheel `5d9f0dcc…`，137s。
