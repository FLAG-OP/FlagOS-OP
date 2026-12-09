# LayerNorm / native_layer_norm

Contributors: 巴合江、何昊. Development in progress; not yet accepted.

This directory implements both ATen forward interfaces with FP32 reductions
and custom first-order backward kernels for input, weight and bias.
The public Python `layer_norm` entry includes autograd. Scoped A1 registration
replaces `native_layer_norm` and `native_layer_norm_backward`, allowing the
composite ATen `layer_norm` path to consume the implementation.

Current supported contract: FP32/FP16/BF16 input and same-dtype affine tensors,
positive normalized dimensions, optional weight/bias and materialized
noncontiguous input. The Biren backend additionally supports zero-sized normalized
dimensions and FP16/BF16 input with FP32 affine parameters: outputs retain input
dtype, statistics and parameter gradients retain FP32. Available affine parameters
must all be FP32 for this mixed mode. These extensions are not enabled on the other
backends pending device validation. Higher-order gradients remain unsupported;
this is not a claim of full ATen equivalence.

`test/compatibility_level.py --device supa` checks empty batches, zero-sized
normalized dimensions, width one and optional/mixed affine parameters through
both public wrappers and A1 registration. Zero-sized normalization follows the
CPU ATen empty-result convention (mean zero, rstd NaN); no reduction kernel is
launched for empty data. For bias-only FP32 affine with low-precision input, the
tested CPU native backward itself errors; that error is retained and gradients
are checked against the independent FP32 mathematical graph instead.

Run from the repository root inside the accelerator environment:

```bash
python ops/layer_norm/example.py --device mlu
# Biren: first build the SUPA library as described in kernel/hardware_level/BUILD.md
python ops/layer_norm/example.py --device supa
```

The default test device is `cuda` (P800 torch_xmlir compatibility).
Use `mlu` for Cambricon and `supa` for Biren. Import the public functions from
`ops.layer_norm.kernel.api`; device selection never silently calls native LayerNorm.
P800 kernels use explicit physical padding, retain the true normalized size in
the denominator, and launch within the backend's device context. Affine gradient
accumulation avoids 2-D reductions rejected by the tested XPU compiler.

Cambricon uses masked Triton loads/stores and tiled affine-gradient reduction,
avoiding the XPU-specific physical padding. Biren uses independent SUPA C++
kernels because the installed Triton has no Biren driver. Its wrapper explicitly
converts vendor COLMAJOR/LINEAR_BIAS tensors to BUFFER_ANY storage on the device.
Logical contiguity alone does not guarantee raw-pointer compatibility on Biren.

The offline BERT regression covers training with dropout zero and, on Biren,
eval/no_grad inference. The tested torch_br version replaces eval-mode nn.LayerNorm
with a vendor operator that bypasses ATen registration. `integration.biren_eval_aten`
explicitly adapts only the supplied model and restores its methods on exit;
this additional integration is not automatic A1 interception of the vendor op.
The inference test compares CPU and same-device native ATen, checks three custom
forward calls, and verifies restoration. The unmodified vendor eval discrepancy
is separately reproducible without importing any custom kernel.

The parallel Biren library uses one 256-thread block per row. Build and select
`libbishe_layernorm_parallel.so` as described in `kernel/hardware_level/BUILD.md`.
The serial implementation and its original performance baseline remain available.
See the [validation snapshot](../nonlinear-validation.md) for platform status.

CPU native ATen provides the dtype/shape oracle. The separate mathematical
reference uses FP32 statistics. Test tolerances are fixed by dtype in the test
runner and maximum absolute errors are logged; these are provisional development
tolerances, pending full edge-case evaluation and final acceptance justification.

See REPORT.md for measured platform results and remaining acceptance
items. Correctness results do not imply speedup over native kernels.
