# aten.sigmoid thead-ppu-c2 真实 vLLM C2 报告

> 本次为未提交工作树实验，表中提交 ID 是基点 HEAD；精确代码身份见 JSON 的
> `git_dirty=true` 和 `source_sha256`。依赖 [FL 兼容补丁](../evidence/ppu-20270102/vllm-fl-compat.patch)，
> 不代表原封预置镜像或模型天然消费独立 Sigmoid。wt-2027-01-02-fix；wt <liyanze1560495@hotmail.com>。

> wt-2026-11-20-fix

| 项 | 结果 |
|---|---|
| profile | `thead-ppu-c2` |
| 状态 | **PASS** |
| consumer | `vllm.v1.sample.Sampler.forward logits`（真实 vLLM EngineCore） |
| 模型 | `/workspace/cache/tmp/flagos_tiny_llama` |
| 提交 | `0f81ac341e83be63295580c37a10e1206fcef85d` |
| 采集时间 | `2027-01-02T03:58:50.761695+00:00` |
| 默认 / 验证路由 | `native` / `triton` |
| 物理可见卡 | `0`；TP=1 |
| 逻辑设备 / seed | `cuda:0` / `20260823` |
| vLLM FlagGems 开关 | `USE_FLAGGEMS=0` |
| 运行时设备 | `PPU-ZW810E`；逻辑序号 `0`；可见 `1` 卡 |
| sigmoid 命中 | `21`；PID 7855=21 hits |
| 生成阶段命中增量 | `17` |
| 请求 / token | `2/2` 请求；`32` token |
| worker 命中 | `True`（命中 PID 与 runner PID 分离） |
| 输出一致 | `True` |
| 证据错误 | `[]` |

## 消费路径

基线组和注入组都在 `vllm.v1.sample.Sampler.forward` 中对逐行归一化的
logits 消费 `aten::sigmoid`。基线使用原生 sigmoid，注入组显式选择 Triton sigmoid。
浮点舍入可能产生并列，按双跑的实际 token 判定一致性。
命中计数来自 EngineCore worker 子进程，不是外层编排进程。

## 输出对拍

- baseline token ids: `[[3, 7, 21, 1, 18, 10, 23, 7, 21, 1, 18, 14, 1, 18, 14, 1], [4, 7, 21, 7, 21, 7, 21, 7, 21, 21, 21, 21, 21, 21, 11, 21]]`
- injected token ids: `[[3, 7, 21, 1, 18, 10, 23, 7, 21, 1, 18, 14, 1, 18, 14, 1], [4, 7, 21, 7, 21, 7, 21, 7, 21, 21, 21, 21, 21, 21, 11, 21]]`
- consumer records: `17`

## 环境与复现

- Python `3.12.3`
- PyTorch `2.11.0+v0.1.0.ppu2.1.0.oe`
- Triton `3.5.0+gitcc5446cf`
- FlagGems `5.4.0+g0d95c2092`
- vLLM `0.24.0+empty`
- vLLM-FL `0.3.0rc2.post3`
- 环境锁 `configs/env/thead-ppu-c2.lock.yaml`（SHA256 `7dc92f20707e5cd767515bca7c91854918c0ee032da2be9b819208cda43967d5`）
- 设备 profile `configs/devices/thead-ppu-c2.yaml`（SHA256 `4def4336f6e1d7d7cdd72ebafc4897cd230d31d24a4ea84679664ffa0a04dd4f`）

```bash
python3 ops/sigmoid/script/c2_real_vllm.py --profile thead-ppu-c2 --model /workspace/cache/tmp/flagos_tiny_llama --visible-devices 0 --tensor-parallel-size 1 --logical-device cuda:0 --seed 20260823 --use-flaggems 0 --out /workspace/ppu-fix-20270102/evidence/c2.json --report /workspace/ppu-development/ops/sigmoid/reports/c2_thead-ppu-c2.md
```

结构化原始证据：[JSON](../evidence/ppu-20270102/c2.json)；从实际采集位置复制，内容保持不变。
