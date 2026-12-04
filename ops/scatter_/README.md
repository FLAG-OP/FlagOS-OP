# aten.scatter_ on T-head PPU ZW810E

Project group: 多精度与训练算子. Triton implementation with A1 backend registration.
Based on PR #62 at `ffb04d32fd4266085dc5ed42a5ddce1d97d80424`;
Ascend PR #63 at `762d0f482f5128640ed3184b069aa761d5f7903d` was read as a
reference only. Neither PR was merged wholesale.

Supports `scatter_.src` and `scatter_.value`, negative dimensions, arbitrary
rank, noncontiguous dense strides, storage offsets, zero-dimensional tensors
and empty indices. Tensor source and destination must have matching dtype;
nonempty indices must be int64. Supported dtypes: bool, uint8, int8/16/32/64,
float16, bfloat16, float32/64. Complex/quantized tensors, lazy conjugate/negative
views, overlapping destinations and aliased inputs are explicitly rejected.
The overlap check is conservative; some legal interleaved strides are rejected.

Repeated Tensor-source indices have an unspecified winning write; tests check
membership in the allowed set and unchanged untargeted positions. Scalar-source
duplicates write the same value. Deterministic-algorithms mode is not supported
by this implementation. Bounds are validated and synchronized before writes.
This validation adds latency. No native fallback exists inside the two covered
overloads. The `reduce` and `value_reduce` overloads are not registered and keep
their native implementations; they are not claimed as developed kernels.

`scatter_triton` direct entry is inference-only. Registration at **CUDA** keeps
native autograd and ADInplaceOrView above the backend; the version increments
exactly once and native leaf mutation checks remain active. Retain the returned
Library. Registration is process-wide; run native references in clean processes.

```bash
python3 ops/scatter_/example.py thead-ppu-sail161 --out ops/scatter_/reports/test-thead.json
python3 ops/scatter_/test/thead_contract.py
python3 ops/scatter_/script/gen_golden.py
python3 ops/scatter_/script/check_accuracy.py --impl triton --device thead-ppu-sail161
python3 scripts/perf_run.py --device thead-ppu-sail161 --pattern ops.scatter_.
python3 tests/thead_foundation_consumer.py
```

The profile selects logical cuda:0 in a single-card container, currently host
physical PPU 11. Recheck availability and mapping before reproducing elsewhere.
Application evidence is **C1 token-selection consumer**, not real vLLM C2.
See [REPORT.md](REPORT.md) and [reports/thead-ppu.md](reports/thead-ppu.md).
