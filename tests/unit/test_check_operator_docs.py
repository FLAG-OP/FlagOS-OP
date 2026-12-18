"""Documentation preflight is read-only and distinguishes gaps from errors."""
import json
from pathlib import Path

import pytest
import yaml

from scripts import check_operator_docs as checker


@pytest.fixture
def tree(tmp_path):
    def write(path, data):
        path = tmp_path / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, allow_unicode=True) if isinstance(data, dict) else data)
        return path
    write("configs/devices/thead-ppu.yaml", {"name": "thead-ppu", "vendor": "thead"})
    write("configs/env/thead-ppu.lock.yaml", {"name": "thead-ppu", "family": "thead"})
    write("ops/foo/manifest.yaml", {"name": "foo", "directory": "foo", "platforms": {"thead": {"profiles": ["thead-ppu"]}}})
    folder = "ops/foo/reports/thead/thead-ppu"
    write("records/thead-ppu.md", "# Actual profile-scoped test record\n")
    data = {"operator": "foo", "family": "thead", "profile": "thead-ppu",
            "evidence": {"profile": "thead-ppu", "level": "C1", "basis": "小型消费者双跑"},
            "summary": {key: {"value": "本环境已验证的实际范围", "source": {"profile": "thead-ppu", "path": "records/thead-ppu.md"}} for key in checker.SUMMARY}}
    write(folder + "/manifest.yaml", data)
    for name in checker.PAGES:
        write(f"{folder}/{name}.md", "# Report\n\n[原始记录](../../../../../records/thead-ppu.md)\n")
    return tmp_path, write, data, folder


def inspect(tree):
    return checker.check_operator_docs("foo", "thead-ppu", tree[0])


def test_complete_read_only_report(tree):
    root = tree[0]
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = inspect(tree)
    assert result["status"] == "passed", result
    assert result["family"] == "thead" and not result["draft"]
    assert not result["errors"] and not result["gaps"]
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_draft_template_gaps_not_structural_failure(tree):
    root, write, data, folder = tree
    data["delivery_status"] = "in-development"
    data.pop("evidence")
    data["summary"] = {key: {"value": "未登记"} for key in checker.SUMMARY}
    write(folder + "/manifest.yaml", data)
    write("ops/foo/manifest.yaml", {"name": "foo", "directory": "foo", "platforms": {}, "delivery_status": "in-development"})
    result = inspect(tree)
    assert result["draft"] and result["status"] == "draft", result
    assert len(result["gaps"]) == 13 and not result["errors"]


@pytest.mark.parametrize("mutation", ("identity", "profile", "family", "registration", "page", "source-profile", "self", "absolute", "escape", "cross-path", "missing-source", "no-source", "level", "c2-report", "json-profile", "link", "absolute-link", "escape-link"))
def test_structural_and_provenance_errors(tree, mutation):
    root, write, data, folder = tree
    source = data["summary"]["accuracy"]["source"]
    if mutation == "identity": data["operator"] = "other"
    elif mutation == "profile": data["profile"] = "other"
    elif mutation == "family": data["family"] = "ascend"
    elif mutation == "registration": write("ops/foo/manifest.yaml", {"name": "foo", "directory": "foo", "platforms": {}})
    elif mutation == "page": (root / folder / "accuracy.md").unlink()
    elif mutation == "source-profile": source["profile"] = "other"
    elif mutation == "self": source["path"] = folder + "/manifest.yaml"
    elif mutation == "absolute": source["path"] = str(root / "records/thead-ppu.md")
    elif mutation == "escape": source["path"] = "../outside.md"
    elif mutation == "cross-path":
        write("ops/foo/reports/thead/other/accuracy.md", "# Another profile")
        source["path"] = "ops/foo/reports/thead/other/accuracy.md"
    elif mutation == "missing-source": source["path"] = "missing.md"
    elif mutation == "no-source": data["summary"]["accuracy"].pop("source")
    elif mutation == "level": data["evidence"]["level"] = "C3"
    elif mutation == "c2-report": data["evidence"]["level"] = "C2"
    elif mutation == "json-profile":
        write("records/wrong.json", '{"profile": "other"}')
        source["path"] = "records/wrong.json"
    elif mutation in ("link", "absolute-link", "escape-link"):
        href = {"link": "missing.md", "absolute-link": str(root / "records/thead-ppu.md"), "escape-link": "../../../../../../outside.md"}[mutation]
        write(folder + "/accuracy.md", f"[bad]({href})")
    write(folder + "/manifest.yaml", data)
    assert inspect(tree)["errors"], mutation


def test_missing_values_are_actionable_gaps(tree):
    _, write, data, folder = tree
    for key in ("dtype", "performance", "e2e"):
        data["summary"][key] = {"value": "待填写，未执行"}
    write(folder + "/manifest.yaml", data)
    result = inspect(tree)
    assert not result["errors"] and len(result["gaps"]) == 3
    assert result["status"] == "incomplete"


def test_cli_strict_and_json_contract(tree, monkeypatch, capsys):
    real_check = checker.check_operator_docs
    monkeypatch.setattr(checker, "check_operator_docs", lambda operator, profile: real_check(operator, profile, tree[0]))
    _, write, data, folder = tree
    data["summary"]["dtype"] = {"value": "未登记"}
    write(folder + "/manifest.yaml", data)
    args = ["--operator", "foo", "--profile", "thead-ppu"]
    assert checker.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {"operator", "profile", "family", "status", "draft", "errors", "gaps"} <= payload.keys()
    assert checker.main(args + ["--strict"]) == 1
    capsys.readouterr()


def test_invalid_identifiers_rejected_before_filesystem_access(tmp_path):
    result = checker.check_operator_docs("../foo", "thead-ppu", tmp_path)
    assert result["errors"]


def test_real_registered_profile_is_readable():
    root = Path(__file__).resolve().parents[2]
    result = checker.check_operator_docs("gelu", "thead-ppu", root)
    assert result["operator"] == "gelu" and result["family"] == "thead"
    assert not any("name/directory" in e or "operator/family/profile" in e for e in result["errors"])
    assert result["gaps"] == [] and result["status"] == "passed", result


def test_other_profile_environment_source_rejected(tree):
    _, write, data, folder = tree
    write("configs/devices/other.yaml", {"name": "other", "vendor": "thead"})
    data["summary"]["dtype"]["source"]["path"] = "configs/devices/other.yaml"
    write(folder + "/manifest.yaml", data)
    assert any("其他 profile" in e for e in inspect(tree)["errors"])


def test_c2_json_requires_profile_and_report_identity(tree):
    _, write, data, folder = tree
    write("records/consumer.json", '{"status": "PASS"}')
    data["evidence"].update(level="C2", report="records/consumer.json")
    write(folder + "/manifest.yaml", data)
    assert any("缺少 profile" in e for e in inspect(tree)["errors"])


def test_draft_strict_and_structure_exit_codes(tree, monkeypatch, capsys):
    real_check = checker.check_operator_docs
    monkeypatch.setattr(checker, "check_operator_docs", lambda operator, profile: real_check(operator, profile, tree[0]))
    _, write, data, folder = tree
    data["delivery_status"] = "in-development"
    write(folder + "/manifest.yaml", data)
    args = ["--operator", "foo", "--profile", "thead-ppu"]
    assert checker.main(args) == 0
    capsys.readouterr()
    assert checker.main(args + ["--strict"]) == 1
    capsys.readouterr()
    data["profile"] = "other"
    write(folder + "/manifest.yaml", data)
    assert checker.main(args) == 1
    assert json.loads(capsys.readouterr().out)["errors"]
