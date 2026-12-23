
## 运行时调整（thead-ppu-c2）

RC2 全量启用下平头哥栈有三个独立缺陷需要候选包自行处理（issue #87），修复落在 `src/flagos_op/runtime.py`，均只对 `thead-ppu-c2` 生效，沿用 #102 的门控模式：只在 FlagGems 确实注册对应 schema 时生效，尊重 include/exclude/cpp_patched，`only`/`context`/`spawn` 行为不变，可通过 `status()` 观测：

1. `square` 可求导伴生（`_AUTOGRAD_COMPANIONS`）：FlagGems 只把非原地 `aten::square` 登记到设备键，取代了 ATen 的 CompositeImplicitAutograd 分解，输入梯度静默丢失。伴生保留 FlagGems kernel 做前向，反向记 `2x`，paired 策略登记（设备键 + Autograd 键）。`square_` 与 `square.out` 保持原样。
2. bool `index_add`/`index_add_` 守卫（`_BOOL_INDEX_ADD_PROFILES`）：FlagGems 的 index_add kernel 下沉到 `tl.atomic_add`，PPU Triton 后端不支持 int1 原子操作，bool 输入直接编译失败。bool 输入分流到 int32 域 OR 语义实现（重复索引按 OR 累积，`alpha=-1` 保留 True），dtype 不匹配逐字复现原生报错，非 bool 输入原路透传。
3. `embedding_backward` 原生回退（`_NATIVE_FALLBACK_PROFILES`）：FlagGems 的该 kernel 在 autograd 引擎反向场景对被 gather 的行返回未初始化内存（引擎外同调用与原生路径均逐位正确）。回退仅将该 host 条目移出注册集，算子保持原生 composite 路径，`status()["native_fallbacks"]` 记录生效项。

复验与缺陷定位见 #87 各轮证据（探针归档于 `probes/thead_ppu_embedding_regress.py`）。
