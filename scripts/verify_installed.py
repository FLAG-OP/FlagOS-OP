#!/usr/bin/env python3
"""Standalone installed-wheel validation. Requires the existing vendor environment.

This verifies small consumers, not engine C2 or full-model acceptance.
The script never installs packages and runs every registration experiment in a
fresh interpreter. Copy this file beside the candidate wheel to use it offline.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import sysconfig
import time
import traceback
import zipfile

MARKER = "FLAGOS_VERIFY_RESULT="
SUPPORTED = {"embedding", "linear", "layer_norm", "native_layer_norm", "gelu", "sdpa_math", "spmm"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify_wheel(wheel):
    """Compare every wheel runtime resource and bootstrap hook with installation."""
    result = {"filename": Path(wheel).name, "sha256": sha256(Path(wheel).read_bytes()),
              "files_verified": 0, "mismatches": []}
    spec = importlib.util.find_spec("flagos_op")
    if spec is None or not spec.origin:
        raise RuntimeError("flagos_op is not installed in this interpreter")
    root = Path(spec.origin).resolve().parent.parent
    result["installed_root"] = str(root)
    with zipfile.ZipFile(wheel) as archive:
        manifest = json.loads(archive.read("flagos_op/manifest.json"))
        for member in archive.namelist():
            if member.endswith("/"):
                continue
            if member.startswith("flagos_op/"):
                installed = root / member
            elif member.endswith(".pth"):
                installed = Path(sysconfig.get_path("purelib")) / Path(member).name
            else:
                continue
            expected = sha256(archive.read(member))
            actual = sha256(installed.read_bytes()) if installed.is_file() else None
            if actual != expected:
                result["mismatches"].append({"file": member, "expected": expected, "installed": actual})
            else:
                result["files_verified"] += 1
    if not result["files_verified"] or result["mismatches"]:
        raise RuntimeError("Installed runtime differs from wheel: " + json.dumps(result))
    return manifest, result


def _synchronize(torch, device):
    backend = getattr(torch, device.split(":")[0], None)
    sync = getattr(backend, "synchronize", None)
    if sync:
        sync()


def _consumer(torch, entry, device, dense_reference=False):
    """Return a reproducible small consumer and its tensor outputs."""
    import math
    op = entry["operator"]
    inputs = []
    def tensor(*shape, grad=False):
        # Python arithmetic fixes the inputs independently of RNG/backend kernels.
        values = [math.sin(i * .37 + .19) * .1 for i in range(math.prod(shape))]
        cpu = torch.tensor(values, dtype=torch.float32, device="cpu").reshape(shape)
        inputs.append({"shape": list(shape), "dtype": str(cpu.dtype), "values": values})
        return cpu.to(device).requires_grad_(grad)
    if op == "embedding":
        weight = tensor(32, 16, grad=True)
        ids = torch.tensor([[1, 1, 3], [2, 0, 4]], device=device)
        if dense_reference:
            # XMLIR lacks native frequency-scaled backward. Prepare its independent
            # oracle before timing, keeping forward on the actual device.
            reference = weight.detach().cpu().requires_grad_()
            ref = torch.nn.functional.embedding(ids.cpu(), reference, padding_idx=0, scale_grad_by_freq=True)
            expected_grad = torch.autograd.grad(ref.sum(), reference)[0].to(device)
        def fn():
            out = torch.nn.functional.embedding(ids, weight, padding_idx=0, scale_grad_by_freq=True)
            grad = expected_grad if dense_reference else torch.autograd.grad(out.sum(), weight)[0]
            return out, grad
    elif op == "linear":
        x, w, b = tensor(2, 8), tensor(4, 8), tensor(4)
        fn = lambda: torch.nn.functional.linear(x, w, b)
    elif op == "gelu":
        x = tensor(2, 16)
        fn = lambda: torch.nn.functional.gelu(x, approximate="none")
    elif op in ("layer_norm", "native_layer_norm"):
        x, w, b = tensor(2, 8), tensor(8), tensor(8)
        if entry.get("schema", "").endswith(".out"):
            out = torch.empty_like(x)
            mean = torch.empty((2, 1), device=device)
            rstd = torch.empty_like(mean)
            fn = lambda: torch.ops.aten.native_layer_norm.out(x, [8], w, b, 1e-5,
                                                             out0=out, out1=mean, out2=rstd)
        elif op == "native_layer_norm":
            fn = lambda: torch.ops.aten.native_layer_norm(x, [8], w, b, 1e-5)
        else:
            fn = lambda: torch.nn.functional.layer_norm(x, [8], w, b, 1e-5)
    elif op == "sdpa_math":
        q, k, v = [tensor(1, 2, 4, 8, grad=True) for _ in range(3)]
        # Exercise actual schema defaults, including omitted dropout_mask/scale/GQA.
        def fn():
            out, prob = torch.ops.aten._scaled_dot_product_attention_math(q, k, v)
            grads = torch.autograd.grad(out.sum() + prob.square().sum(), (q, k, v))
            return out, prob, *grads
    elif op == "spmm":
        crow = torch.tensor([0, 2, 3, 4], dtype=torch.int64, device=device)
        col = torch.tensor([0, 2, 1, 2], dtype=torch.int64, device=device)
        values = torch.tensor([.2, -.3, .4, .5], device=device, requires_grad=True)
        rhs = tensor(3, 4, grad=True)
        def fn():
            # Rebuild each graph so repeated calls exercise a real training step.
            if dense_reference:
                rows = torch.tensor([0, 0, 1, 2], device=device)
                dense = torch.zeros((3, 3), device=device).index_put((rows, col), values)
                out = dense @ rhs
            else:
                sparse = torch.sparse_csr_tensor(crow, col, values, size=(3, 3), device=device)
                out = torch.sparse.mm(sparse, rhs)
            loss = out.square().mean()
            grads = torch.autograd.grad(loss, (values, rhs))
            return out, loss, *grads
    else:
        raise RuntimeError("No consumer defined for " + op)
    if op not in ("embedding", "sdpa_math", "spmm"):
        fn = torch.inference_mode()(fn)
    if entry.get("registration") == "paired":
        # Exercise the device key separately from the training step.
        if op == "embedding":
            forward = lambda: torch.nn.functional.embedding(ids, weight)
        elif op == "sdpa_math":
            forward = lambda: torch.ops.aten._scaled_dot_product_attention_math(q, k, v)
        else:
            raise RuntimeError(f"Missing paired inference consumer: {op}")
        fn.inference = torch.inference_mode()(forward)
    fn.input_sha256 = sha256(json.dumps({"operator": op, "tensors": inputs,
        "fixed_indices_version": 2}, sort_keys=True).encode())
    return fn


def _flatten(torch, output):
    if isinstance(output, torch.Tensor):
        return {"shape": list(output.shape), "dtype": str(output.dtype),
                "values": output.detach().cpu().double().reshape(-1).tolist()}
    if isinstance(output, (list, tuple)):
        return [_flatten(torch, x) for x in output]
    return output


def _measure(torch, fn, device):
    def consume_step():
        result = fn()
        primary = result[0] if isinstance(result, (tuple, list)) else result
        # A small downstream loss consumes the result instead of merely creating it.
        consumed = primary.float().square().mean()
        return result, consumed
    output, downstream = consume_step()
    _synchronize(torch, device)
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        output, downstream = consume_step()
        _synchronize(torch, device)
        samples.append((time.perf_counter() - start) * 1000)
    return {"output": _flatten(torch, output), "consumer_output": _flatten(torch, downstream),
            "input_sha256": fn.input_sha256,
            "median_ms": statistics.median(samples),
            "samples_ms": samples, "iterations": len(samples)}


def _worker(payload):
    import torch
    if "profile" in payload:
        name = payload["profile"]["device_names"][0]
        backend = getattr(torch, name, None)
        if hasattr(backend, "set_device"):
            backend.set_device(payload["device"])
    import flag_gems
    import flagos_op
    diagnostics = flagos_op.status()
    if payload["mode"] == "probe":
        if not diagnostics.get("attached") or not diagnostics.get("profile"):
            raise RuntimeError("Unknown installed stack: " + json.dumps(diagnostics))
        return {"status": "passed", "diagnostics": diagnostics,
                "profile": diagnostics["profile"], "environment": {
                    "torch": str(torch.__version__),
                    "flag_gems": str(getattr(flag_gems, "__version__", "unknown")),
                    "python": sys.version}}
    if payload["mode"] != "baseline" and (not diagnostics.get("attached") or
            diagnostics.get("profile") != payload["profile"]["name"]):
        raise RuntimeError("Unknown or mismatched installed stack: " + json.dumps(diagnostics))
    device = payload["profile"].get("device_names", ["cuda"])[0] + ":" + str(payload["device"])
    if device.startswith("cpu:"):
        device = "cpu"
    backend = getattr(torch, device.split(":")[0], None)
    if hasattr(backend, "set_device"):
        backend.set_device(payload["device"])
        if payload["mode"] != "baseline" and payload["profile"].get("model_names"):
            current = str(backend.get_device_name())
            if current != diagnostics["hardware"]["model_name"]:
                raise RuntimeError(f"Selected device model differs from detected stack: {current}")
    entries = payload["entries"]
    if payload["mode"] == "baseline" and diagnostics.get("attached"):
        raise RuntimeError("FLAGOS_OP_DISABLE=1 did not disable integration")
    only = [e.get("function_name", e["operator"]) for e in entries]
    output = {}
    # Allocate every input and output buffer before FlagGems replaces any kernel.
    consumers = {e.get("schema", e["operator"]): _consumer(torch, e, device,
                 payload["mode"] == "baseline") for e in entries}
    references = {e.get("schema", e["operator"]): _consumer(torch, e, device,
                  e["operator"] in ("spmm", "embedding")) for e in entries} if payload["mode"] == "context" else {}
    def consume():
        for entry in entries:
            schema = entry.get("schema", entry["operator"])
            consumer = consumers[schema]
            before = flagos_op.status()["operators"].get(schema, {}).get("hits", 0)
            result = _measure(torch, consumer, device)
            after = flagos_op.status()["operators"].get(schema, {}).get("hits", 0)
            if payload["mode"] != "baseline" and after <= before:
                raise RuntimeError(f"No primary consumer hits for {schema}")
            if hasattr(consumer, "inference"):
                result["inference_output"] = _flatten(torch, consumer.inference())
                now = flagos_op.status()["operators"].get(schema, {}).get("hits", 0)
                result["inference_hits"] = now - after
                if payload["mode"] != "baseline" and now <= after:
                    raise RuntimeError(f"No inference-mode hits for {schema}")
            output[schema] = result
    if payload["mode"] == "context":
        before = {}
        for e in entries:
            schema = e.get("schema", e["operator"])
            before[schema] = _flatten(torch, references[schema]())
        with flag_gems.use_gems(include=only):
            consume()
        exited = flagos_op.status()
        hits_before = {k: v.get("hits", 0) for k, v in exited.get("operators", {}).items()}
        after = {}
        for e in entries:
            schema = e.get("schema", e["operator"])
            after[schema] = _flatten(torch, references[schema]())
        hits_after = {k: v.get("hits", 0) for k, v in flagos_op.status().get("operators", {}).items()}
        if hits_before != hits_after or before != after:
            raise RuntimeError("use_gems context did not restore baseline behavior")
    else:
        if payload["mode"] == "only":
            flag_gems.only_enable(include=only)
        elif payload["mode"] == "all":
            flag_gems.enable()
        consume()
    diagnostics = flagos_op.status()
    if payload["mode"] != "baseline":
        for entry in entries:
            schema = entry.get("schema", entry["operator"])
            record = diagnostics.get("operators", {}).get(schema, {})
            if record.get("hits", 0) <= 0:
                raise RuntimeError("No successful custom hits for " + schema + ": " + json.dumps(record))
    return {"status": "passed", "outputs": output, "diagnostics": diagnostics,
            "environment": {"torch": str(torch.__version__), "flag_gems": str(getattr(flag_gems, "__version__", "unknown")),
                            "python": sys.version, "device": device}}


def _spawn_target(payload, queue):
    try:
        queue.put(_worker(payload))
    except Exception:
        queue.put(_failure_result())


def _failure_result():
    result = {"status": "failed", "error": traceback.format_exc()}
    installed = sys.modules.get("flagos_op")
    if installed is not None:
        try:
            result["diagnostics"] = installed.status()
        except Exception:
            pass
    return result


def _run_spawn(payload, timeout=150):
    """Bound queue waits and always reap workers, including aborts before put()."""
    import multiprocessing
    import queue as queue_module
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    proc = context.Process(target=_spawn_target, args=(payload, queue))
    try:
        proc.start()
        deadline = time.monotonic() + timeout
        while True:
            try:
                result = queue.get(timeout=min(.2, max(.001, deadline - time.monotonic())))
                break
            except queue_module.Empty:
                if proc.exitcode is not None:
                    raise RuntimeError("Spawn worker exited without a result, exit " + str(proc.exitcode))
                if time.monotonic() >= deadline:
                    raise TimeoutError("Spawn worker result timed out")
        proc.join(timeout=10)
        if proc.is_alive():
            raise RuntimeError("Spawn worker did not exit")
        if proc.exitcode:
            raise RuntimeError("Spawn worker exit " + str(proc.exitcode))
        return result
    finally:
        if proc.pid is not None:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join()
            proc.close()
        queue.close()
        queue.join_thread()


def run_worker(payload, timeout=180):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["FLAGOS_OP_DISABLE"] = "1" if payload["mode"] == "baseline" else "0"
    try:
        result = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--_worker"],
            input=json.dumps(payload), text=True, capture_output=True, env=env, timeout=timeout)
        marked = [line[len(MARKER):] for line in result.stdout.splitlines() if line.startswith(MARKER)]
        parsed = json.loads(marked[-1]) if marked else {"status": "failed", "error": "Worker returned no result"}
        parsed.update(returncode=result.returncode, stderr=result.stderr[-12000:])
        if result.returncode:
            parsed["status"] = "failed"
        return parsed
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def compare_outputs(reference, actual, atol=5e-4, rtol=5e-4):
    """Compare the entire nested consumer output, rejecting NaN and missing data."""
    import math
    if isinstance(reference, dict):
        return (isinstance(actual, dict) and reference.get("shape") == actual.get("shape")
                and reference.get("dtype") == actual.get("dtype")
                and "values" in reference and "values" in actual
                and compare_outputs(reference["values"], actual["values"], atol, rtol))
    if isinstance(reference, list):
        return isinstance(actual, list) and len(reference) == len(actual) and all(
            compare_outputs(x, y, atol, rtol) for x, y in zip(reference, actual))
    if reference is None:
        return actual is None
    return (isinstance(reference, (float, int)) and isinstance(actual, (float, int)) and
            math.isfinite(reference) and math.isfinite(actual) and
            abs(reference - actual) <= atol + rtol * abs(reference))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel")
    parser.add_argument("--output")
    parser.add_argument("--profile")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    os.environ.pop("PYTHONPATH", None)
    if args._worker:
        try:
            payload = json.load(sys.stdin)
            if payload.get("spawn"):
                result = _run_spawn(payload)
            else:
                result = _worker(payload)
        except Exception:
            result = _failure_result()
        try:
            encoded = json.dumps(result, allow_nan=False)
        except (ValueError, TypeError):
            result = {"status": "failed", "error": "Worker returned nonfinite or unserializable output"}
            encoded = json.dumps(result)
        print(MARKER + encoded)
        return 0 if result["status"] == "passed" else 1
    if not args.wheel or not args.output:
        parser.error("--wheel and --output are required")
    if args.device < 0:
        parser.error("--device must be a nonnegative device index")
    report = {"schema_version": 1, "kind": "installed-wheel-light-consumer",
              "scope": "light-consumer-not-engine-c2", "status": "failed", "cases": [], "errors": [],
              "profile": args.profile, "wheel_sha256": None}
    try:
        report["wheel_sha256"] = sha256(Path(args.wheel).read_bytes())
        manifest, report["wheel"] = verify_wheel(args.wheel)
        profiles = [p for p in manifest["profiles"] if not args.profile or p["name"] == args.profile]
        if not profiles:
            raise RuntimeError("Requested profile is absent from candidate manifest")
        # Probe once without consuming any op; never run every software stack.
        probe = run_worker({"mode": "probe", "device": args.device})
        report["profile_probe"] = probe
        if probe["status"] != "passed":
            failure = probe.get("error") or probe.get("stderr") or "No probe diagnostics"
            reason = failure.strip().splitlines()[-1] if failure.strip() else "No probe diagnostics"
            raise RuntimeError("Installed stack probe failed: " + reason)
        matches = [p for p in profiles if p["name"] == probe.get("profile")]
        if len(matches) != 1:
            raise RuntimeError("Detected stack does not match requested candidate profile")
        profile = matches[0]
        entries = [e for e in manifest["entries"] if e["profile"] == profile["name"]
                   and e.get("enabled", True)]
        unsupported = [e["operator"] for e in entries if e["operator"] not in SUPPORTED]
        if unsupported:
            raise RuntimeError("Missing consumers for candidate entries: " + repr(unsupported))
        if not entries:
            raise RuntimeError("Detected profile has no supported candidate consumers")
        report["profile"] = profile["name"]
        report["environment"] = probe.get("environment", {})
        report["cases"] = []
        base_payload = {"profile": profile, "device": args.device}
        baseline = run_worker({**base_payload, "entries": entries, "mode": "baseline"})
        report["cases"].append({"name": "native-baseline", "mode": "baseline", "hits": 0,
                                "output_match": baseline["status"] == "passed", **baseline})
        if baseline["status"] != "passed":
            raise RuntimeError("Native/dense-reference baseline failed")
        scenarios = [("only-isolated", "only", [e], False) for e in entries]
        scenarios += [("all", "all", entries, False), ("context", "context", entries, False),
                      ("spawn", "only", entries, True)]
        for name, mode, selected, spawn in scenarios:
            result = run_worker({**base_payload, "entries": selected, "mode": mode, "spawn": spawn})
            for entry in selected:
                schema = entry.get("schema", entry["operator"])
                expected = baseline["outputs"].get(schema)
                measurement = result.get("outputs", {}).get(schema)
                matched = (expected is not None and measurement is not None
                    and bool(expected.get("input_sha256"))
                    and expected["input_sha256"] == measurement.get("input_sha256")
                    and compare_outputs(expected["output"], measurement["output"])
                    and compare_outputs(expected.get("inference_output"), measurement.get("inference_output"))
                    and compare_outputs(expected.get("consumer_output"), measurement.get("consumer_output")))
                case = {**result, "name": name, "mode": "spawn" if spawn else mode,
                    "operator": entry["operator"], "schema": schema, "output_match": matched,
                    "hits": result.get("diagnostics", {}).get("operators", {}).get(schema, {}).get("hits", 0)}
                if not matched:
                    case.update(status="failed", error=case.get("error", "Output/gradient mismatch for " + schema))
                report["cases"].append(case)
        report["status"] = "passed" if all(c["status"] == "passed" for c in report["cases"]) else "failed"
    except Exception:
        report["errors"].append(traceback.format_exc())
    try:
        encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    except (ValueError, TypeError):
        report.update(status="failed", cases=[])
        report["errors"].append("Report contained nonfinite or unserializable output")
        encoded = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    Path(args.output).write_text(encoded + "\n")
    summary = {"status": report["status"], "output": str(Path(args.output).resolve())}
    if report["status"] != "passed":
        failures = report["errors"] or [c.get("error") for c in report["cases"] if c.get("error")]
        if failures:
            summary["error"] = failures[0].strip().splitlines()[-1][:500]
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    if not sys.flags.isolated:
        os.environ.pop("PYTHONPATH", None)
        os.execv(sys.executable, [sys.executable, "-I", str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(main())
