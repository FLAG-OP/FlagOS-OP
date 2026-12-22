"""Exercise a copied operator template through its CPU delivery commands."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml


TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "operator"


def _load(path):
    spec = importlib.util.spec_from_file_location("template_regression", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def operator_copy(tmp_path):
    root = tmp_path / "sample_operator"
    shutil.copytree(TEMPLATE, root, ignore=shutil.ignore_patterns("__pycache__"))
    for path in root.rglob("*"):
        if path.suffix in (".py", ".yaml", ".md"):
            path.write_text(path.read_text().replace("my_op", "sample_operator"))
    spec_path = root / "goldendata" / "inputs_spec.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    spec["cases"] = [{
        "name": "multiple_shapes", "shapes": [[2, 3], [3, 5]],
        "dtypes": ["float32", "float16", "bfloat16"],
        "distribution": "normal", "scale": 2.0, "special": [],
    }]
    spec["seeds_per_case"] = 2
    spec_path.write_text(yaml.safe_dump(spec))
    return root


def _generate(root, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["gen_golden.py", "--device", "cpu"])
    assert _load(root / "script" / "gen_golden.py").main() == 0
    return root / "goldendata"


def test_template_multiple_shapes_keep_all_golden_files(operator_copy, monkeypatch):
    golden = _generate(operator_copy, monkeypatch)
    index = json.loads((golden / "index.json").read_text())
    names = [case["file"] for case in index["files"]]
    assert len(names) == len(set(names)) == 12
    assert len(list((golden / "data").glob("*.pt"))) == 12
    payloads = [torch.load(golden / name, weights_only=False) for name in names]
    assert {tuple(payload["shape"]) for payload in payloads} == {(2, 3), (3, 5)}
    assert len({payload["seed"] for payload in payloads}) == 12
    for impl in ("reference", "torch"):
        monkeypatch.setattr(sys, "argv", ["check_accuracy.py", "--impl", impl,
                                         "--device", "cpu"])
        assert _load(operator_copy / "script" / "check_accuracy.py").main() == 0


@pytest.mark.parametrize("layer", ["op_level", "framework_level"])
def test_template_unfinished_layers_fail(operator_copy, layer):
    module = _load(operator_copy / "test" / f"{layer}.py")
    with pytest.raises(NotImplementedError):
        module.run(SimpleNamespace(torch_device="cpu"))


def test_template_rejects_empty_golden_index(operator_copy, monkeypatch):
    (operator_copy / "goldendata" / "index.json").write_text('{"files": []}')
    monkeypatch.setattr(sys, "argv", ["check_accuracy.py", "--device", "cpu"])
    with pytest.raises(ValueError, match="黄金索引为空"):
        _load(operator_copy / "script" / "check_accuracy.py").main()


def test_template_rejects_modified_golden_file(operator_copy, monkeypatch):
    golden = _generate(operator_copy, monkeypatch)
    index = json.loads((golden / "index.json").read_text())
    path = golden / index["files"][0]["file"]
    path.write_bytes(path.read_bytes() + b"changed")
    monkeypatch.setattr(sys, "argv", ["check_accuracy.py", "--device", "cpu"])
    with pytest.raises(ValueError, match="黄金文件校验失败"):
        _load(operator_copy / "script" / "check_accuracy.py").main()


def test_template_rejects_wrong_candidate_output(operator_copy, monkeypatch):
    _generate(operator_copy, monkeypatch)
    candidate = operator_copy / "kernel" / "wrong.py"
    candidate.write_text("def wrong(x, gate):\n    return x * 0 + 100\n")
    monkeypatch.setattr(sys, "argv", ["check_accuracy.py", "--device", "cpu",
                                     "--impl", "kernel/wrong.py:wrong"])
    assert _load(operator_copy / "script" / "check_accuracy.py").main() == 1


def test_template_default_specials_and_24_cases(operator_copy, monkeypatch):
    spec_path = operator_copy / "goldendata" / "inputs_spec.yaml"
    spec_path.write_text((TEMPLATE / "goldendata" / "inputs_spec.yaml").read_text())
    golden = _generate(operator_copy, monkeypatch)
    index = json.loads((golden / "index.json").read_text())
    assert len(index["files"]) == 24
    for item in index["files"]:
        payload = torch.load(golden / item["file"], weights_only=False)
        for tensor in payload["inputs"]:
            flat = tensor.flatten()
            if payload["case"] == "long_tail":
                magnitude = torch.finfo(tensor.dtype).max / 2
                assert torch.all(flat[16:24:2] == magnitude)
                assert torch.all(flat[17:24:2] == -magnitude)
            if payload["case"] == "extreme":
                assert torch.all(flat[:8] == 0)
                assert torch.all(flat[8:16:2] == 1e4)
                assert torch.all(flat[9:16:2] == -1e4)
    for impl in ("reference", "torch"):
        monkeypatch.setattr(sys, "argv", ["check_accuracy.py", "--impl", impl,
                                         "--device", "cpu"])
        assert _load(operator_copy / "script" / "check_accuracy.py").main() == 0


def test_template_duplicate_output_rejected_before_writing(operator_copy, monkeypatch):
    path = operator_copy / "goldendata" / "inputs_spec.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["cases"][0]["shapes"].append([2, 3])
    path.write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(sys, "argv", ["gen_golden.py", "--device", "cpu"])
    with pytest.raises(ValueError, match="黄金生成路径重复"):
        _load(operator_copy / "script" / "gen_golden.py").main()
    assert not list((operator_copy / "goldendata" / "data").glob("*.pt"))


def test_template_duplicate_index_rejected(operator_copy, monkeypatch):
    golden = _generate(operator_copy, monkeypatch)
    path = golden / "index.json"
    index = json.loads(path.read_text())
    duplicate = dict(index["files"][0])
    duplicate["file"] = "./" + duplicate["file"]
    index["files"].append(duplicate)
    path.write_text(json.dumps(index))
    monkeypatch.setattr(sys, "argv", ["check_accuracy.py", "--device", "cpu"])
    with pytest.raises(ValueError, match="重复文件路径"):
        _load(operator_copy / "script" / "check_accuracy.py").main()


def test_template_relative_metric_needs_only_relative_tolerance(operator_copy, monkeypatch):
    golden = _generate(operator_copy, monkeypatch)
    path = golden / "index.json"
    index = json.loads(path.read_text())
    index["metric"] = "relative"
    index["tolerance"] = {"relative": 0.05}
    path.write_text(json.dumps(index))
    monkeypatch.setattr(sys, "argv", ["check_accuracy.py", "--impl", "torch",
                                     "--device", "cpu"])
    assert _load(operator_copy / "script" / "check_accuracy.py").main() == 0


def test_template_rejects_wrong_output_dtype(operator_copy, monkeypatch):
    _generate(operator_copy, monkeypatch)
    (operator_copy / "kernel" / "wrong.py").write_text(
        "def wrong(x, gate):\n    return (x.float() * gate.float()).double()\n")
    monkeypatch.setattr(sys, "argv", ["check_accuracy.py", "--device", "cpu",
                                     "--impl", "kernel/wrong.py:wrong"])
    with pytest.raises(ValueError, match="输出 dtype 不一致"):
        _load(operator_copy / "script" / "check_accuracy.py").main()
