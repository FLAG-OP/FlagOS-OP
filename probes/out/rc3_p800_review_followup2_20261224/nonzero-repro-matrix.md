# P800 nonzero_kernel 崩溃/数值对照矩阵（每格 = 独立进程 ×3）

环境：一次性 venv + flag_gems==5.0.0 + torch_xmlir 1.0.0.1，物理 XPU2（`CUDA_VISIBLE_DEVICES=2`）。
最小复现（5 行，100% 崩溃）：

```python
import torch, flag_gems
flag_gems.enable()
x = (torch.rand(1 << 12, device="cuda") > 0.5)
torch.nonzero(x)   # RuntimeError: error code= 719, unspecified launch failure
```

注入态分尺寸：n=4096/1048576/9999999/16777216 → 0/4 全崩（首 rep 即崩）。
注入态对照：native nonzero OK；注入 cumsum 数值 OK（对 CPU 参考逐位一致）；
显式 `flag_gems.ops.nonzero.nonzero()` OK 但数值错（同 maskzero=False 模式）；
注入 float1d OK 但数值错；注入 bool1d/bool2d 100% 崩溃。

kernel 启动参数矩阵（裸 libentry 复刻 + `n_elements: tl.constexpr`，BS=next_power_of_2(cdiv(n,12))=131072）：

| isCloseUnrollControl | is_use_mask_zero | 崩溃 | 数值 |
|---|---|---|---|
| True | True | 0/3 OK | — |
| – | True | 0/3 OK | — |
| True | – | 3/3 OK | OK |
| True | False | 3/3 OK | **错**（数量对、约半行索引错） |
| – | – | 3/3 OK | OK |

错值样例（fp32 设备 vs fp64 CPU 参考，maskzero=False）：ref 行 [0,2,3,4,6,...] got [1,2,3,5,...]，
dvalues 最大差 1e2 量级——masked scatter store 被按全量写处理。
顶层 `flag_gems/ops/nonzero.py`（无扩展参数、BLOCK_SIZE=1024）与昆仑芯后端版本的差异：
heuristic 值、`n_elements: tl.constexpr`、`isCloseUnrollControl/is_use_mask_zero` 扩展参数。
