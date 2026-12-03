# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 解析反向） |
| 重载集 | 本栈 `int/Dimname/int_out`（**无 int_dtype**）; `Library.impl` 必须按 **`softmax.int`** 重载名绑定——裸名绑定注册到无 schema 空壳, 调用永不命中（op 层实证） |
| dtype 语义 | h2f 仅 Half（厂商限制, 实证）; bf16→fp32 走同 dtype 计算 + cast |
| 反向 | dX = Y⊙(g − (Y⊙g).sum(dim))（输出保存复用, 免重算） |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身 → 基键口径使用 `softmax_ppu_direct`:
  按 ATen SoftMax.cpp 组合复刻——fp16 输入 + dtype=fp32（CUDA 兼容栈）
  走 h2f; 其余 dtype 情形**先转再算**（真机实证「先算再转」与原生分化
  max|diff|≈1.3e-4, 不可用）; 计算显式走 ``_softmax.out``——同进程注册
  ops._softmax 时落入其 ``.out`` 基键直调 → **双 ATen 入口同链路消费,
  命中分别计数**。
- **逐位一致实证**: 本栈真机 softmax ≡ _softmax（成对委托, 逐位）;
  C2 引擎双跑 token 逐位一致（采样路径 softmax 4 次/模型）。
- **边界**: 生产注册仍 AutogradCUDA。
## 2. p800-kunlunxin（issue #64, 本轮）

> 同上环境; 取证 §2.1/§2.4。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`，按 **`softmax.int` 重载名绑定**（本栈重载集 int/Dimname/int_out, 无 int_dtype; 按裸名注册到空壳永不命中——thead 侧同结论） |
| redispatch 键 | 后端键 CUDA 的 ``softmax.int`` 组合（dtype 转换由组合处理, 真机 rel 2.5e-7） |
| 原生精度 | fp16 2.4e-4 / bf16 2.0e-3 / fp32 3.6e-7（含反向; 尾块 3072/5000/5120; NaN/-inf/大 logits 边界） |
| 安装版 FlagGems | `_softmax` kernel (32,3072) fp16 **kernel exception（719）**→ 不路由 |
