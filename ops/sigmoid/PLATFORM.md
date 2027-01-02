# sigmoid 平台绑定清单

<!-- wt-2027-01-02-fix; wt <liyanze1560495@hotmail.com> -->

| 项目 | P800 | PPU |
|---|---|---|
| 已有实测 profile | `p800-kunlunxin-gems5` | `thead-ppu-c2` |
| 硬件 / 栈 | Kunlunxin P800 / FlagGems 5.0，历史验收 | PPU-ZW810E / FlagGems 5.4、Triton 导入 3.6.0 |
| CUDA 兼容设备 | 是 | 是；不能仅靠 `device.type` 区分 |
| 后端选择 | 保留 `torch_xmlir` 探测与原 P800 分支优先级 | XMLIR 分支未选中后，核对 FlagGems runtime vendor=`thead` |
| 候选实现 | `backends/kunlunxin.py` pointwise/codegen | `backends/thead_ppu.py`，固定 BLOCK=1024、num_warps=4 |
| dtype | fp16/bf16/fp32 | fp16/bf16/fp32，统一 fp32 中间计算 |
| 注册键 | `AutogradCUDA` + `CUDA` | 同一双键契约，覆盖推理 `inference_mode` |
| 默认 / 验证路由 | native / 显式 triton | native / 显式 triton |
| 证据 | 历史 C1，P800 C2 仍保留原失败状态 | 本轮 C1 + 显式 sampler 真实 C2；待审阅 |

本次没有修改 P800 backend、通用 `triton_level.py` 或 reference，相关文件与基点内容相同。
P800 路由和注册契约通过 CPU 回归，本轮没有重新运行 P800 真机测试。

PPU 注册接受 `thead`、`thead-ppu`、`thead-ppu-c2`，显式选择这些名称时必须检测到实际
`thead` runtime。登记的本轮实测软件栈仅为 `thead-ppu-c2`；不声称旧 `thead-ppu`
开发栈也已复验。多厂商库共存仍按上表保留原 XMLIR 优先级，本轮 PPU 镜像没有 XMLIR。

## 公共语义和边界

- 空张量不发射 kernel；标量按长度 1 处理后恢复 shape。
- 原公共连续 255 元素无 mask 专用路径继续保留，并在 PPU 三种 dtype 中复验。
- 其他 PPU 浮点 strided 输入走固定 1024 调度，非连续输入先 `contiguous()`。
- int32/int64/bool 仍通过原生 redispatch 返回 float32；其他未优化类型不作优化声明。
- 不承诺保留输入 stride。`sigmoid_`、out、backward 和训练注册不在交付范围。

## 环境和复现

软件包与 [既有 PPU C2 环境锁](../../configs/env/thead-ppu-c2.lock.yaml) 核对通过；
本轮实际驱动为 1.5.3-5239a4，编译器 LLVM 13.0.1 / PPU 2.1.0。
硬件快照和实际包版本见 [environment.json](evidence/ppu-20270102/environment.json)。

真实 vLLM 依赖个人容器中的 FL 兼容补丁，已保留
[补丁](evidence/ppu-20270102/vllm-fl-compat.patch)和文件哈希。未修改共享镜像，
不能把本轮结果表述为原封预置镜像可直接通过。

```bash
export CUDA_VISIBLE_DEVICES="${PPU_CARD:?set an authorized physical card}"
export SIGMOID_TEST_DEVICE=cuda:0
python3 scripts/check_env.py --device thead-ppu-c2 --require-model
python3 ops/sigmoid/example.py thead-ppu-c2
python3 ops/sigmoid/script/gen_golden.py --device cpu --out /workspace/golden
python3 ops/sigmoid/script/check_accuracy.py --impl triton --device cuda:0 --golden /workspace/golden
python3 ops/sigmoid/script/bench_matrix.py --profile thead-ppu-c2 --out /workspace/perf_sigmoid_ppu.json
```

`SIGMOID_TEST_DEVICE` 只适配算子本地入口的逻辑设备。物理卡仍由
`CUDA_VISIBLE_DEVICES` 指定，不把物理 5 错当成隔离后的逻辑 5；共享 YAML 不改。
模型可通过 `FLAGOS_MODEL_PATH` 指向已提供模型，详见 [本轮报告](reports/ppu-20270102.md)。
