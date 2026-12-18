"""Conservative model detection for vendor APIs returning a generic GPU name."""
import hashlib
import json
import re
import shutil
import subprocess
import sys


def inventory(output):
    """Parse complete xpu-smi device rows, including unknown device models."""
    rows = []
    for line in output.splitlines():
        if "Processes:" in line:
            break
        if re.match(r"^\s*\|\s*\d+\s+", line):
            match = re.match(r"^\s*\|\s*(\d+)\s+(.+?)\s+\|\s*([0-9a-fA-F]{8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])\s", line)
            if not match:
                raise ValueError("Unrecognized xpu-smi device row")
            index, name, pci = match.groups()
            if not re.match(r"^P800(?:\s|$)", name):
                raise ValueError("xpu-smi inventory is mixed or not P800")
            rows.append({"index": int(index), "model": "P800", "pci_bus_id": pci.lower()})
    if (not rows or sorted(r["index"] for r in rows) != list(range(len(rows)))
            or len({r["pci_bus_id"] for r in rows}) != len(rows)):
        raise ValueError("Incomplete or duplicate xpu-smi inventory")
    return [{"index": r["index"], "model": r["model"]} for r in rows]


def detect(torch, vendor, device):
    result = {"vendor_name": vendor, "device_name": device,
              "model_name": None, "model_error": None}
    try:
        api = getattr(torch, device.lower())
        raw = str(api.get_device_name())
        result["model_name"] = raw
        if vendor.lower() != "kunlunxin" or device.lower() != "cuda" or raw != "GPU":
            return result
        if "torch_xmlir" not in sys.modules or not api.is_available():
            raise ValueError("Generic GPU model needs an active XMLIR device")
        count, selected = int(api.device_count()), int(api.current_device())
        if not 0 <= selected < count:
            raise ValueError("Invalid visible device selection")
        visible = [str(api.get_device_name(i)) for i in range(count)]
        if any(n != "GPU" and not re.match(r"^P800(?:\s|$)", n) for n in visible):
            raise ValueError("Mixed or unknown visible accelerator models")
        command = shutil.which("xpu-smi")
        if command is None:
            raise ValueError("xpu-smi is unavailable")
        proc = subprocess.run([command], capture_output=True, text=True, timeout=5, check=True)
        output = proc.stdout
        if len(output) > 65536:
            raise ValueError("Unexpectedly large xpu-smi inventory")
        rows = inventory(output)
        if count > len(rows):
            raise ValueError("Visible devices exceed xpu-smi inventory")
        result.update(model_name="P800", model_evidence={
            "source": "xpu-smi-homogeneous-inventory", "raw_model_name": raw,
            "logical_device": selected, "visible_count": count, "visible_models": visible,
            "inventory": rows,
            "inventory_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        })
    except Exception as exc:
        result["model_error"] = f"{type(exc).__name__}: {exc}"
    return result


def valid_evidence(hardware):
    """Check that fallback evidence preserves its inventory and visibility proof."""
    evidence = hardware.get("model_evidence")
    if evidence is None:
        return True
    try:
        rows = evidence["inventory"]
        visible = evidence["visible_models"]
        count = evidence["visible_count"]
        return (hardware["vendor_name"].lower() == "kunlunxin"
                and hardware["device_name"].lower() == "cuda"
                and hardware["model_name"] == "P800"
                and evidence["source"] == "xpu-smi-homogeneous-inventory"
                and evidence["raw_model_name"] == "GPU"
                and type(count) is int and count == len(visible) and 0 < count <= len(rows)
                and type(evidence["logical_device"]) is int
                and 0 <= evidence["logical_device"] < count
                and all(n == "GPU" or re.match(r"^P800(?:\s|$)", n) for n in visible)
                and all(set(r) == {"index", "model"} and type(r["index"]) is int
                        and r["index"] >= 0 and r["model"] == "P800" for r in rows)
                and sorted(r["index"] for r in rows) == list(range(len(rows)))
                and hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
                == evidence["inventory_sha256"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
