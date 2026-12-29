# RC4/RC5 统一候选 · P800 5.0 正式整包验收：37/37（2026-12-29）

统一候选 v0.17.0rc4 lineage（PR #121 分支构建的 wheel `5d9f0dcc…`，源码
`b0f5557` = `b7ca2cad` + linear 路由伴生）在 p800-kunlunxin-gems5 环境
（torch 2.9.0+cu129 / torch_xmlir 1.0.0.1 / FlagGems 5.0.0 环境锁，
物理 XPU0）完成官方五步验收。

## 结果

| 步骤 | 结果 |
|---|---|
| manage / develop / upstream | rc=0 |
| **source** | **rc=0 —— 27/27 case 全部通过，overall status=passed、errors=[]**（劣化期 0/27 → 节点恢复后全绿；`source-27cases/`） |
| **installed** | **rc=0 —— 37/37 全部通过，overall status=passed，cleanup=restored**（`installed-37items/`、`check-qualification-validated.json`） |

`scripts/check_qualification.py` 输出：**`validated: ["p800-kunlunxin-gems5"]`、
`errors: []`**（missing 的 5 个 profile 为本单范围外的其他平台，各自单独验收）。
linear 四模式全部通过（自然 `F.linear`/`nn.Linear` 命中 hits=6）。

## 环境依赖清单（如实区分）

### 候选 wheel 内（PR #121，`p800_linear_route.py`）

- P800 `linear` 入口注册时：模块级补丁 `torch_xmlir.nn.linear.force_nn_linear = "1"`
  （厂商官方转换开关的运行时等价），使自然 `F.linear`/`nn.Linear` 回到
  `aten::linear` → FlagGems `linear` 命中；
- 注册复合 `aten::linear_backward`（XPU+CPU，XMLIR 1.0.0.1 未实现该入口），
  按 ATen LinearBlas 语义分解为 `mm`/`sum`。
- 门控/回退：仅 XMLIR `1.0.0.1` + vendor 模块含 `force_nn_linear`；
  `FLAGOS_OP_DISABLE=1` 或卸载候选后不安装，行为与原生一致。

### 环境侧临时补丁（FlagGems 5.0.0 site-packages，不在候选 wheel 内）

`runtime/backend/_kunlunxin/enable_configs.yaml`（`enable-configs-final.yaml`）
+ `runtime/config.py` v2 修复（`arch_name` UnboundLocalError + `unused=None`
读取 vendor 默认 yaml）。exclude 清单（全部为"FlagGems kernel 数值/稳定性
缺陷、原生 XMLIR 实现正确"的算子）：

| 被排除 | FlagGems kernel 缺陷 | 原生替代 |
|---|---|---|
| `nonzero` | masked scatter store 触发 XPU 719 崩溃 | `aten::nonzero` 数值正确 |
| `index_add` / `index_add_` | **丢重复索引的第一个累加**（本验收新定位：SpMM 首个非零元素丢失、embedding backward 重复索引行梯度错） | `aten::index_add_` 正确 |
| `embedding_backward` / `embedding_dense_backward` | 原子累加竞态（非确定性丢累加，行梯度错） | XMLIR 原生 `embedding_backward` 正确（`scale_grad_by_freq=False` 路径） |
| `matmul` / `mm` / `addmm` / `bmm` / `baddbmm` | fp32 数值偏差（CSR SpMM 对照偏 0.1425；3×3 小矩阵量级） | 原生 `aten::mm` 正确 |

`index_add` 家族缺陷为本轮新定位（元素级：`out[0]` 恰为第二个累加项
`contrib[1]`、首个累加 `contrib[0]` 丢失；对照 `ia_probe` only/all 数据）。
`matmul` 家族偏差经 A/B 对照定位（only 逐位正确 / all 偏 0.1425）。
**上游问题单建议**：向 FlagGems 上游提交上述 kernel 的 P800 数值问题
（重复索引累加竞态、matmul 数值），采纳后可移除对应 exclude。

### linear 反向的补充说明

复合 `linear_backward` 当前以 CPU 路径为主（ATen linear derivative 在本栈
携带 CPU 参数；数值对照 CPU 参考全对齐 gx 1.2e-5 / gw 3.8e-5）。后续可升级
为 XPU 原生实现（性能项，正确性收敛后）。

## 已知残留（如实）

- softmax/_softmax 计数顺序异常（首错后 diagnostics 显示后续入口 hits=7）：
  计数显示层问题，原始 JSON 原样保留；本轮 37/37 运行中无首错，该异常不再
  触发路径上。
- 本栈 CPU 张量上 torch_xmlir 的 `F.linear` backward 数值与数学参考不一致、
  `@`/matmul 丢 autograd 链（vendor CPU 分支缺陷；真机 XPU 路径不受影响）。
