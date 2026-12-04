# scatter_ 真武开发分册

基于 PR62 的 int64 stride 地址计算，PPU Triton 256-lane masked tile，标量先按目标dtype转设备单元素buffer；调用前 bounds reduction+同步，无覆盖overload内fallback。

参考：PR62 ffb04d32fd4266085dc5ed42a5ddce1d97d80424 的 ops/scatter_/{kernel/triton_level.py,validation.py,register.py,test/,script/,goldendata/}；PR63 762d0f482f5128640ed3184b069aa761d5f7903d 的 kernel/triton_level.py、validation.py、register.py、PLATFORM.md；FlagGems4.2.0 ops/scatter.py 只读参考（hash见environment.json）。

详细范围、命令和限制见 [真武报告](thead-ppu.md)。
