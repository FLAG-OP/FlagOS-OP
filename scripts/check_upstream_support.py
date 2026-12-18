#!/usr/bin/env python3
"""Offline upstream inventory and isolated forward probes, independent of the wheel."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

MARKER = "FLAGOS_UPSTREAM_RESULT="
PROBES = ("aten.t", "aten.split", "aten._scaled_dot_product_efficient_attention",
          "aten._flash_attention_forward", "aten._scaled_dot_product_flash_attention")
WORKER_CONTEXT = {}


def inventory(root):
    root = Path(root)
    ledger = json.loads((root / "configs/delivery/ledger.json").read_text())
    upstream = json.loads((root / "configs/delivery/upstream.json").read_text())
    rows = []
    for row in ledger["operators"]:
        if row["priority"] not in ("P0", "P1") or not row["group"].startswith(("稠密", "稀疏")):
            continue
        source = upstream["operators"].get(row["operator"])
        rows.append({**row, "source_evidence": source,
                     "source_status": "pinned-source-present" if source else "not-established",
                     "device_executable": "not-tested",
                     "probe_selected": row["operator"] in PROBES})
    return {"source_commit": upstream["commit"], "source_version": upstream["version"],
            "source_rule": upstream["rule"], "rows": rows}


def run_child(command, timeout):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["FLAGOS_OP_DISABLE"] = "1"
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", env=env, start_new_session=True)
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
    diagnostic = {"returncode": proc.returncode, "stdout": stdout, "stderr": stderr}
    if timed_out:
        return {"status": "timeout", "timeout_seconds": timeout, **diagnostic}
    if proc.returncode < 0:
        return {"status": "signal", "signal": -proc.returncode, **diagnostic}
    records = [line[len(MARKER):] for line in stdout.splitlines() if line.startswith(MARKER)]
    if proc.returncode or len(records) != 1:
        return {"status": "process-error", **diagnostic}
    try:
        result = json.loads(records[0])
        if not isinstance(result, dict) or result.get("status") not in ("passed", "failed"):
            raise ValueError("Invalid worker result")
    except (ValueError, TypeError):
        return {"status": "invalid-result", **diagnostic}
    return {**result, **diagnostic}


def worker(operator, mode, platform, device):
    # The parent sets DISABLE before Python startup, including .pth processing.
    if os.environ.get("FLAGOS_OP_DISABLE") != "1":
        raise RuntimeError("FLAGOS_OP_DISABLE=1 must be set before interpreter startup")
    if platform == "ascend":
        importlib.import_module("torch_npu")
    elif platform == "kunlunxin":
        importlib.import_module("torch_xmlir")
    import torch
    if device.split(":")[0] != {"ascend": "npu", "thead": "cuda", "kunlunxin": "cuda", "cpu": "cpu"}[platform]:
        raise ValueError("Device type does not match the requested platform")
    if "flagos_op.runtime" in sys.modules:
        raise RuntimeError("Installed candidate runtime was imported despite disabling it")
    # All inputs and the independent CPU reference exist before enable().
    x = torch.tensor([math.sin(i * .17) for i in range(24)]).reshape(4, 6)
    identity = {"platform_requested": platform, "device_requested": device,
                "torch_version": torch.__version__, "hardware_validated": False}
    WORKER_CONTEXT["environment"] = identity
    if device != "cpu":
        api = getattr(torch, device.split(":")[0])
        identity["device_model"] = api.get_device_name(torch.device(device))
    fn = (torch.ops.aten.split.Tensor if operator == "aten.split"
          else getattr(torch.ops.aten, operator.removeprefix("aten.")).default)
    schema = str(fn._schema)
    WORKER_CONTEXT["schema"] = schema
    if operator == "aten.t":
        reference, inputs = [x.T.contiguous()], [x.to(device)]
        call = lambda: [fn(inputs[0])]
    elif operator == "aten.split":
        reference, inputs = [x[:2].clone(), x[2:].clone()], [x.to(device)]
        call = lambda: list(fn(inputs[0], 2, 0))
    else:
        shape = (2, 4, 64, 32)
        count = math.prod(shape)
        tensors = [torch.tensor([math.sin(i * .07 + offset) * .3 for i in range(count)],
                                dtype=torch.float16).reshape(shape) for offset in (0., .2, .4)]
        q, k, v = [t.float() for t in tensors]
        probability = torch.softmax(q @ k.transpose(-1, -2) * (shape[-1] ** -.5), -1)
        reference = [(probability @ v).to(torch.float16)]
        inputs = [t.to(device) for t in tensors]
        if operator == "aten._scaled_dot_product_efficient_attention":
            call = lambda: list(fn(*inputs, None, True, 0., False))
        elif operator == "aten._flash_attention_forward":
            # This lower-level entry uses BSHD, unlike the public SDPA entries.
            inputs = [t.transpose(1, 2).contiguous() for t in inputs]
            call = lambda: list(fn(*inputs, None, None, inputs[0].shape[1],
                                   inputs[1].shape[1], 0., False, False))
        else:
            call = lambda: list(fn(*inputs, 0., False, False))
    input_hash = hashlib.sha256(json.dumps([t.cpu().tolist() for t in inputs],
                                           allow_nan=False).encode()).hexdigest()
    WORKER_CONTEXT["input_sha256"] = input_hash
    identity["flag_gems_enabled"] = mode == "flaggems"
    if mode == "flaggems":
        gems = importlib.import_module("flag_gems")
        identity["flag_gems_version"] = getattr(gems, "__version__", None)
        gems.enable()
    outputs = call()
    WORKER_CONTEXT["device_executable"] = True
    if operator in ("aten.t", "aten.split"):
        assert len(outputs) == len(reference), "Unexpected result count"
    else:
        assert len(outputs) == len(fn._schema.returns), "Unexpected result arity"
    actual = outputs[:len(reference)]
    if operator == "aten._flash_attention_forward":
        # Compare the output with the independent BHSD CPU reference.
        actual = [actual[0].transpose(1, 2)]
    for a, b in zip(actual, reference):
        assert a.shape == b.shape and a.dtype == b.dtype, "Output shape or dtype mismatch"
        torch.testing.assert_close(a.cpu(), b, atol=.006 if len(inputs) == 3 else 0.,
                                   rtol=.03 if len(inputs) == 3 else 0., equal_nan=False)
    if "flagos_op.runtime" in sys.modules:
        raise RuntimeError("Candidate runtime participated in an upstream-only probe")
    return {"status": "passed", "device_executable": True, "schema": schema,
            "environment": identity, "input_sha256": input_hash, "output_match": True,
            "dispatch_source": "unknown",
            "scope": ("small-forward-only; attention fp16 dense BSHD, BHSD reference, dropout=0, no mask"
                      if operator == "aten._flash_attention_forward" else
                      "small-forward-only; attention fp16 dense BHSD, dropout=0, no mask"),
            "outputs": [{"shape": list(t.shape), "dtype": str(t.dtype)}
                        if isinstance(t, torch.Tensor) else {"type": type(t).__name__}
                        for t in outputs]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--platform", choices=("ascend", "thead", "kunlunxin", "cpu"))
    parser.add_argument("--device")
    parser.add_argument("--timeout", type=float, default=120.)
    parser.add_argument("--operators", nargs="+", choices=PROBES, default=list(PROBES))
    parser.add_argument("--worker", nargs=2, metavar=("OPERATOR", "MODE"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        try:
            result = worker(*args.worker, args.platform, args.device)
        except Exception as exc:
            result = {"status": "failed", "device_executable": False,
                      "output_match": False, "dispatch_source": "unknown",
                      **WORKER_CONTEXT,
                      "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        print(MARKER + json.dumps(result, allow_nan=False))
        return 0
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not args.plan_only and (not args.platform or not args.device):
        parser.error("Probes require explicit --platform and --device")
    report = {"schema_version": 1, "kind": "upstream-support-evidence",
              "scope": "upstream-only; failures do not block custom-wheel acceptance",
              "inventory": inventory(args.root), "cases": []}
    if not args.plan_only:
        for op in args.operators:
            for mode in ("native", "flaggems"):
                command = [sys.executable, "-I", str(Path(__file__).resolve()),
                           "--worker", op, mode, "--platform", args.platform, "--device", args.device]
                case = run_child(command, args.timeout)
                report["cases"].append({"operator": op, "mode": mode, **case})
    failed = sum(c["status"] != "passed" for c in report["cases"])
    report["status"] = "plan-only" if args.plan_only else "completed-with-failures" if failed else "completed"
    report["failed_probes"] = failed
    report["limitations"] = ["Pinned upstream source is not platform execution evidence.",
                            "Successful execution does not identify the dispatcher implementation.",
                            "Only selected small forward inputs were tested; no gradients or models."]
    output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
