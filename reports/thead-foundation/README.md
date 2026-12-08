# 真武810E 八算子实测交付记录

> **2026-12-04更新**：已补真实vLLM C2，5项通过验收器待审阅；detach启动注入失败、
> 延迟注入零命中；detach_/result_type按设计不适用A1 C2。
> 详见 [C2实际报告](c2/README.md)。下文“C2未验证”为首轮交付历史状态，以本更新为准。

实现已保存；规定范围内设备功能验证通过；**待项目验收**。报告总状态PARTIAL。
首份性能基线独立复测通过；不声明相对历史版本无回归或真实vLLM C2通过。全部开发/验证运行在专用容器；
文件持久挂载到 `/bmcp_lvm_fs/daizijian/flagos-op-task/workspace/FlagOS-OP`。
未push、未创建PR、未升级宿主环境；只使用一张映射卡。

## 来源与复现

remote `https://github.com/FLAG-OP/FlagOS-OP.git`，分支 `feat/thead-foundation-scatter`，
基线 `a19d4562b842714c0f3e93f43f2de470373fd886`。原无工作副本。
git协议连接失败，使用GitHub归档与signed commit API恢复原提交；tree和commit哈希均匹配，
是浅仓库，未伪造新提交。参考清单与PR状态见 [references.json](references.json)。
PR34/62/63仍open；PR42已merged。未合并其他平台整份PR。
未找到适用AGENTS.md；已读README/CONTRIBUTING/INSTALL及其开发、测试、集成、设备、验收文档。

进入命令：

```bash
docker -H unix:///bmcp_lvm_fs/daizijian/flagos-op-task/runtime/docker.sock exec -it \
  -w /workspace/FlagOS-OP daizijian-flagos-op-zw810e bash
python3 -m pytest tests/test_thead_foundation.py -q --disable-warnings
python3 ops/scatter_/example.py thead-ppu-sail161
python3 ops/scatter_/test/thead_contract.py
python3 tests/thead_foundation_consumer.py
python3 -m pytest tests/unit -q --disable-warnings
python3 scripts/check_env.py --device thead-ppu-sail161
python3 scripts/build_ops_index.py --check
```

## 逐算子黄金

| 算子 | pass / fail / skip | 消费者 | 接入 |
|---|---|---|---|
| empty_strided | 30 / 0 / 0 | C1 | CUDA注册命中 |
| empty_like | 168 / 0 / 0 | C1 | CUDA注册命中 |
| detach_ | 36 / 0 / 0 | C1 | 直调；A1不适用 |
| detach | 36 / 0 / 0 | C1 | CUDA注册命中 |
| item | 36 / 0 / 0 | C1 | CUDA注册命中 |
| _local_scalar_dense | 36 / 0 / 0 | C1 | CUDA注册命中 |
| result_type | 8 / 0 / 0 | C1 | 直调；A1不适用 |
| scatter_ | 41 / 0 / 0 | C1 | CUDA注册命中 |

前7个example日志、生成/黄金日志和独立进程契约在本目录；scatter证据在
`ops/scatter_/reports/`。各算子 `reports/thead-ppu.md` 列明实现、参考、范围、命令和限制。
原有detach_/result_type framework脚本只消费原生函数，不能支撑C1；本次新八算子消费者
显式调用仓库实现并计数，提供新的C1证据。六个A1同时注册无递归，输出对照通过。

## 性能与未完成验收

[performance.json](performance.json)保留20条最终测量。scatter两形状约99/103µs，
原生约13µs、FlagGems约52/53µs（都含clone重置）；验证优先的同步范围检查和Python启动占较大比例，
不声称优化完成。基础算子也不声称kernel加速。
首次compare输出NEW20后，保存新profile首份基线，再进行独立采样。
最终compare输出20 OK / FAIL0 / WARN0 / NEW0；分配view身份修正后受影响用例再测通过。
基线：`perf/baselines/thead-ppu-sail161.json`；结果：`perf-compare-final.log`。
这只是首份基线的重复性检查，不能外推为历史版本无回归或性能优于原生。
分发样例实测9.8µs/7%，不能外推成本算子的专属数值。
FlagGems4.2.0补齐sqlalchemy2.0.44后导入成功；scatter三方27组精确一致、两形状性能已测。
该版本探测vendor为nvidia，但实际设备/编译器为PPU；前7个算子无公开实现，第三方对照不适用。
vLLM0.10.0包存在，但未配置模型或验证插件，不声称C2。
ops/test_packaging.py硬编码torch_npu，本环境不能执行其Ascend端到端部分；
全八算子包态导入和六A1同进程消费由新C1脚本验证。

关键边界：scatter不接管reduce，复杂dtype/重叠/别名/确定性模式拒绝，direct推理限定；
_local_scalar_dense保留当前原生首元素语义；原生委托明确不属于自研kernel。
需要维护者确认范围、性能门禁与原生委托验收口径后才能宣称项目验收完成。
