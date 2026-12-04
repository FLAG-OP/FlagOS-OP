"""P800-specific portions of the shared GELU three-level test entrypoints."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OP_DIR))

# wt-2026-12-04-fix
# wt <liyanze1560495@hotmail.com>


def _bench(function, device: str, warmup: int = 20, iters: int = 100) -> float:
    import torch
    for _ in range(warmup):
        function()
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(iters):
        function()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / iters


def _record_error(got, expected, current: float) -> float:
    import torch
    finite = torch.isfinite(expected.float())
    if not bool(finite.any()):
        return current
    error = (got.float()[finite] - expected.float()[finite]).abs()
    return max(current, error.max().item())


def run_kernel(profile):
    import torch
    from kernel.kunlunxin import gelu_kunlunxin
    from reference import gelu_reference

    device = profile.torch_device
    tolerances = {
        torch.bfloat16: 1e-2,
        torch.float16: 1e-2,
        torch.float32: 1e-5,
    }
    modes = ("none", "tanh")
    shapes = [
        (), (1,), (17,), (255,), (256,), (257,), (511,), (512,), (513,),
        (65535,), (65536,), (65537,), (64, 1024), (1, 14336),
        (8, 5000), (7, 4097), (2, 128, 768), (2, 64, 4096),
        (1, 4, 32, 512),
    ]
    max_abs = 0.0
    cases = 0

    for shape in shapes:
        for dtype, tolerance in tolerances.items():
            source = torch.randn(shape, dtype=torch.float32).to(
                device=device, dtype=dtype)
            for approximate in modes:
                got = gelu_kunlunxin(source, approximate)
                expected = gelu_reference(source, approximate)
                torch.testing.assert_close(
                    got, expected, atol=tolerance, rtol=0.0, equal_nan=True)
                assert got.shape == source.shape and got.dtype == source.dtype
                max_abs = _record_error(got, expected, max_abs)
                cases += 1

    for dtype, tolerance in tolerances.items():
        layouts = [
            torch.randn(129, 67, dtype=dtype, device=device).t(),
            torch.randn(128, 130, dtype=dtype, device=device)[::2, 1::3],
            torch.randn(1, 257, dtype=dtype, device=device).expand(8, 257),
        ]
        for source in layouts:
            for approximate in modes:
                got = gelu_kunlunxin(source, approximate)
                expected = gelu_reference(source, approximate)
                torch.testing.assert_close(
                    got, expected, atol=tolerance, rtol=0.0, equal_nan=True)
                max_abs = _record_error(got, expected, max_abs)
                cases += 1

    values = [
        -float("inf"), -100.0, -20.0, -10.0, -5.0, -3.0, -1.0,
        -0.0, 0.0, 1.0, 3.0, 5.0, 10.0, 20.0, 100.0,
        float("inf"), float("nan"),
    ]
    for dtype, tolerance in tolerances.items():
        empty = torch.empty((0, 7), dtype=dtype, device=device)
        special = torch.tensor(values, dtype=dtype, device=device)
        for approximate in modes:
            empty_out = gelu_kunlunxin(empty, approximate)
            assert empty_out.shape == empty.shape and empty_out.dtype == dtype
            cases += 1
            got = gelu_kunlunxin(special, approximate)
            expected = gelu_reference(special, approximate)
            torch.testing.assert_close(
                got, expected, atol=tolerance, rtol=0.0, equal_nan=True)
            assert torch.equal(torch.isnan(got), torch.isnan(expected))
            assert torch.equal(torch.isinf(got), torch.isinf(expected))
            finite_inputs = torch.isfinite(special)
            assert bool(torch.isfinite(got[finite_inputs]).all())
            max_abs = _record_error(got, expected, max_abs)
            cases += 1

    for dtype in (torch.int32, torch.int64, torch.bool):
        try:
            gelu_kunlunxin(torch.ones(8, dtype=dtype, device=device), "none")
        except (RuntimeError, NotImplementedError, ValueError):
            cases += 1
        else:
            raise AssertionError(f"{dtype} should preserve native GELU error")

    try:
        gelu_kunlunxin(torch.ones(8, device=device), "invalid")
    except RuntimeError:
        cases += 1
    else:
        raise AssertionError("invalid approximate did not fail")

    sentinel_x = torch.randn(64, 1024, dtype=torch.bfloat16, device=device)
    for approximate in modes:
        first = gelu_kunlunxin(sentinel_x, approximate)
        assert torch.equal(first, gelu_kunlunxin(sentinel_x, approximate))
        assert not torch.equal(first, gelu_kunlunxin(sentinel_x + 1, approximate))

    perf_x = torch.randn(2, 64, 4096, dtype=torch.bfloat16, device=device)
    custom_ms = _bench(lambda: gelu_kunlunxin(perf_x, "tanh"), device)
    native_ms = _bench(
        lambda: torch.nn.functional.gelu(perf_x, approximate="tanh"), device)
    return {
        "ok": True, "platform": "kunlunxin", "cases": cases,
        "shape_count": len(shapes), "modes": list(modes),
        "dtypes": ["float16", "bfloat16", "float32"],
        "max_abs": max_abs, "sentinel": "deterministic+sensitive",
        "custom_ms": round(custom_ms, 6), "native_ms": round(native_ms, 6),
        "latency_ratio": round(custom_ms / native_ms, 4),
    }


def run_op(profile):
    import torch
    import torch.nn.functional as F
    from register import register_a1

    device = profile.torch_device
    valid = []
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        source = torch.randn(2, 64, 4096, dtype=torch.float32).to(
            device=device, dtype=dtype)
        for approximate in ("none", "tanh"):
            valid.append((source, approximate,
                          F.gelu(source, approximate=approximate).clone()))
    for source in (
        torch.randn(129, 67, device=device).t(),
        torch.empty(0, 7, device=device),
    ):
        for approximate in ("none", "tanh"):
            valid.append((source, approximate,
                          F.gelu(source, approximate=approximate).clone()))

    counter = {"n": 0}
    library = register_a1(
        profile.dispatch_key, counter=counter, platform=profile.name)
    assert library is not None
    tolerance = {
        torch.float16: 1e-2, torch.bfloat16: 1e-2, torch.float32: 1e-5}
    for source, approximate, expected in valid:
        output = F.gelu(source, approximate=approximate)
        torch.testing.assert_close(
            output, expected, atol=tolerance[source.dtype], rtol=0.0,
            equal_nan=True)
    assert counter["n"] == len(valid)

    for dtype in (torch.int32, torch.int64, torch.bool):
        try:
            F.gelu(torch.ones(8, dtype=dtype, device=device))
        except (RuntimeError, NotImplementedError, ValueError):
            pass
        else:
            raise AssertionError(f"{dtype} should preserve native GELU error")
    try:
        F.gelu(torch.ones(8, device=device), approximate="invalid")
    except RuntimeError:
        pass
    else:
        raise AssertionError("invalid approximate did not fail")
    assert counter["n"] == len(valid) + 4
    return {
        "ok": True, "platform": "kunlunxin",
        "registered": f"aten::gelu@{profile.dispatch_key}",
        "intercepted_calls": counter["n"], "valid_calls": len(valid),
    }


def _mini_transformer(device: str, dtype_name: str, approximate: str):
    import torch
    import torch.nn.functional as F
    dtype = getattr(torch, dtype_name)
    generator = torch.Generator().manual_seed(20261106)
    x = torch.randn(2, 64, 4096, generator=generator).to(
        device=device, dtype=dtype)
    bias = torch.randn(4096, generator=generator).to(
        device=device, dtype=dtype) * 0.02
    gate = torch.randn(2, 64, 4096, generator=generator).to(
        device=device, dtype=dtype)
    return (F.gelu(x + bias, approximate=approximate) * gate).float().mean(-1)


def _child(out_path: str, register: bool, device: str, dispatch_key: str,
           platform: str, dtype_name: str, approximate: str) -> None:
    if register:
        from register import register_a1
        counter = {"n": 0}
        register_a1(dispatch_key, counter=counter, platform=platform)
    else:
        counter = {"n": 0}
    output = _mini_transformer(device, dtype_name, approximate)
    import torch
    torch.save(output.cpu(), out_path + ".pt")
    Path(out_path).write_text(json.dumps({"calls": counter["n"]}))


def _run_child(register: bool, profile, dtype_name: str, approximate: str):
    import torch
    with tempfile.TemporaryDirectory() as directory:
        output_path = os.path.join(directory, "result.json")
        command = [
            sys.executable, str(Path(__file__).resolve()), "--child", output_path,
            "--torch-device", profile.torch_device,
            "--dispatch-key", profile.dispatch_key, "--platform", profile.name,
            "--dtype", dtype_name, "--approximate", approximate,
        ]
        if register:
            command.append("--register")
        subprocess.run(command, check=True, cwd=str(ROOT), env=os.environ.copy())
        return (json.loads(Path(output_path).read_text()),
                torch.load(output_path + ".pt"))


def run_framework(profile):
    import torch
    results = {}
    total_calls = 0
    for dtype_name, tolerance in (
        ("float16", 1e-3), ("bfloat16", 1e-3), ("float32", 1e-5),
    ):
        for approximate in ("none", "tanh"):
            _, baseline = _run_child(False, profile, dtype_name, approximate)
            metadata, plugged = _run_child(True, profile, dtype_name, approximate)
            assert metadata["calls"] == 1
            torch.testing.assert_close(plugged, baseline, atol=tolerance, rtol=0.0)
            results[f"{dtype_name}/{approximate}"] = {
                "calls": 1, "output_match": True}
            total_calls += 1
    return {
        "ok": True, "platform": "kunlunxin",
        "evidence": "C1-mini-transformer-mlp",
        "application_shape": [2, 64, 4096], "results": results,
        "calls": total_calls,
    }


if __name__ == "__main__" and "--child" in sys.argv:
    _child(
        sys.argv[sys.argv.index("--child") + 1], "--register" in sys.argv,
        sys.argv[sys.argv.index("--torch-device") + 1],
        sys.argv[sys.argv.index("--dispatch-key") + 1],
        sys.argv[sys.argv.index("--platform") + 1],
        sys.argv[sys.argv.index("--dtype") + 1],
        sys.argv[sys.argv.index("--approximate") + 1],
    )
