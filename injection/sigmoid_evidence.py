"""Run-bound phase marker shared by the runner and EngineCore processes."""
from __future__ import annotations

# wt-2027-01-02-fix
# wt <liyanze1560495@hotmail.com>

import json
import os
import tempfile
import time
from pathlib import Path

PHASES = {"warmup", "generation", "finished"}


def publish_phase(phase: str) -> float:
    if phase not in PHASES:
        raise ValueError(f"Invalid sigmoid phase: {phase}")
    timestamp = time.time()
    target = os.environ.get("A1_SIGMOID_PHASE_FILE")
    if not target:
        return timestamp
    run_id = os.environ.get("FLAGOS_C2_RUN_ID")
    if not run_id:
        raise ValueError("Phase publication requires FLAGOS_C2_RUN_ID")
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"run_id": run_id, "phase": phase,
                       "timestamp": timestamp, "runner_pid": os.getpid()}, handle)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return timestamp


def current_phase() -> str:
    target = os.environ.get("A1_SIGMOID_PHASE_FILE")
    if not target:
        # Compatibility for callers outside the phase-aware C2 harness.
        return "generation"
    try:
        payload = json.loads(Path(target).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "warmup"
    if (not isinstance(payload, dict)
            or not os.environ.get("FLAGOS_C2_RUN_ID")
            or payload.get("run_id") != os.environ["FLAGOS_C2_RUN_ID"]
            or payload.get("phase") not in PHASES):
        raise ValueError("Invalid or foreign sigmoid phase marker")
    return payload["phase"]
