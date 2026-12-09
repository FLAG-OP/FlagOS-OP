# Biren SUPA backend

The inspected Biren image contains only AMD/NVIDIA Triton drivers. The independent
SUPA G-mode implementation is compiled using the installed brcc toolchain instead.
It performs FP32 two-pass statistics, dx reduction and affine-gradient accumulation
on the accelerator. FP16/BF16 inputs are staged as FP32 and outputs cast back by
PyTorch; conversion and synchronization overhead is included in end-to-end timings.

Inside `biren-kernel-dev:v1`, with the source mounted at `/data/FlagOS-OP`:

```bash
source /usr/local/birensupa/sdk/latest/scripts/brsw_set_env.sh
mkdir -p /data/build
cd /data/build
brcc -O2 -fPIC --supa-gpu-arch=br100 -std=c++17 \
  /data/FlagOS-OP/ops/layer_norm/kernel/hardware_level/layer_norm.su \
  -c -o layer_norm.o
brcc --supa-link --supa-gpu-arch=br100 -shared layer_norm.o -o libbishe_layernorm.so
export BISHE_BIREN_LIBRARY=/data/build/libbishe_layernorm.so
```

Only br100 device bitcode is installed in this SDK. Do not copy the SDK example's
br100,br110 multi-target flags without checking the installed device libraries.
The wrapper synchronizes before/after launches to safely cross PyTorch and SUPA
default-stream execution. This is a correctness-first implementation; it is not
graph-capture compatible and does not claim a competitive latency.

The wrapper must stage all tensors into fresh BUFFER_ANY allocations. Device
contiguous strides do not imply plain storage: BERT inputs use COLMAJOR and
parameters can use LINEAR_BIAS. Materialize strided views before the on-device
copy, and do not replace this conversion with a no-op contiguous/clone shortcut.

Tested library SHA256:
`a1048e7efff94c3e3b5319f57425000a87c9ce353a357b5d5ccbeb0341f0b60b`.

## Parallel row implementation (2026-09-23)

`layer_norm_parallel.su` assigns 256 threads to each row and reduces their
partial sums through shared memory. Forward and input-gradient reductions are
parallel; the affine-gradient kernel retains its independent-column scheme.
The serial source above remains available for reproducing the original baseline.

```bash
brcc -O2 -fPIC --supa-gpu-arch=br100 -std=c++17 \
  /data/FlagOS-OP/ops/layer_norm/kernel/hardware_level/layer_norm_parallel.su \
  -c -o parallel.o
brcc --supa-link --supa-gpu-arch=br100 -shared parallel.o \
  -o libbishe_layernorm_parallel.so
export BISHE_BIREN_LIBRARY="$PWD/libbishe_layernorm_parallel.so"
```

Validated parallel library SHA256:
`fc70c3dea62bd9bfc6a430fce9b8f3749dad0f8a17b54cbf11c587fcb0918682`.
Source SHA256: `6797fd0959774a7e42db6224ef6a45fd4b3c44344d77dd435cc8d77eb33966ed`.

For Biren BERT inference, explicitly wrap the chosen model in
`ops.layer_norm.integration.biren_eval_aten(model)` inside `registered(...)`.
This is a model-local adapter in addition to A1 registration: the unmodified
vendor eval shortcut bypasses ATen. It restores methods on normal and exceptional
exit; do not concurrently run that same model during adaptation.
Run `test/framework_eval.py --device supa` to verify CPU and native-ATen agreement,
three custom forward hits, and restoration. The standalone
`test/repro_biren_vendor_eval.py` records the vendor-only discrepancy independently.
