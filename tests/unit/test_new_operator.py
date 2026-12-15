from pathlib import Path
import re
import shutil

import pytest
import yaml

from scripts.new_operator import ROOT, create
from scripts.operator_reports import aggregate, outputs, SECTIONS, ITEMS
from scripts.check_operator_docs import check_operator_docs


@pytest.fixture
def repo(tmp_path):
    shutil.copytree(ROOT / "templates", tmp_path / "templates")
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (tmp_path / "ops").mkdir()
    return tmp_path


def test_new_operator_renames_template_and_keeps_pending_out_of_inventory(repo):
    destination = create("new_dense_op", "thead-ppu", repo)
    manifest = yaml.safe_load((destination / "manifest.yaml").read_text())
    assert manifest["delivery_status"] == "in-development"
    assert manifest["platforms"] == {}
    assert manifest["group"] is None and manifest["route"] is None
    assert "new_dense_op" in (destination / "example.py").read_text()
    assert "my_op" not in (destination / "register.py").read_text()
    folder = destination / "reports/thead/thead-ppu"
    assert (folder / "evidence").is_dir()
    profile = yaml.safe_load((folder / "manifest.yaml").read_text())
    assert profile["operator"] == "new_dense_op"
    assert profile["profile"] == "thead-ppu"
    assert "evidence" not in profile
    assert all((folder / name).is_file() for name in (
        "README.md", "development.md", "accuracy.md", "performance.md", "test-report.md", "e2e.md", "evidence.md"))
    meta = yaml.safe_load((repo / "configs/operator_catalog.yaml").read_text())
    meta["operator_order"] = []
    (repo / "configs/operator_catalog.yaml").write_text(yaml.safe_dump(meta))
    assert aggregate(repo)["operators"] == []


def test_second_platform_preserves_existing_operator_and_history(repo):
    destination = create("parallel_op", "thead-ppu", repo)
    manifest = destination / "manifest.yaml"
    delivered = yaml.safe_load(manifest.read_text())
    delivered.pop("delivery_status")
    delivered["platforms"] = {"thead": {"profiles": ["thead-ppu"]}}
    manifest.write_text(yaml.safe_dump(delivered))
    (destination / "kernel/custom.py").write_text("keep my implementation\n")
    before = {p.relative_to(destination): p.read_bytes() for p in destination.rglob("*") if p.is_file()}
    folder = create("parallel_op", "ascend910", repo)
    assert folder == destination / "reports/ascend/ascend910"
    for relative, content in before.items():
        assert (destination / relative).read_bytes() == content
    assert yaml.safe_load((folder / "manifest.yaml").read_text())["family"] == "ascend"


def test_duplicate_unknown_and_unsafe_names_leave_workspace_unchanged(repo):
    create("unique_op", "thead-ppu", repo)
    before = {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}
    for name, profile in [("unique_op", "thead-ppu"), ("new_op", "unknown"),
                          ("../escape", "thead-ppu"), ("class", "thead-ppu"),
                          ("new_op", "../thead-ppu")]:
        with pytest.raises(ValueError):
            create(name, profile, repo)
    assert before == {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}


def test_existing_delivered_profile_and_unmanaged_directory_are_rejected(repo):
    base = create("delivered_op", "thead-ppu", repo)
    path = base / "manifest.yaml"
    op = yaml.safe_load(path.read_text())
    op["platforms"] = {"thead": {"profiles": ["thead-ppu"]}}
    path.write_text(yaml.safe_dump(op))
    with pytest.raises(ValueError, match="already delivered"):
        create("delivered_op", "thead-ppu", repo)
    (repo / "ops/unmanaged").mkdir()
    with pytest.raises(ValueError, match="no manifest"):
        create("unmanaged", "ascend910", repo)


def test_skill_and_scaffold_keep_one_source_of_documentation(repo):
    assert (ROOT / ".agents/skills/flagos-op-docs/SKILL.md").resolve() == (
        ROOT / "templates/operator/skills/flagos-op-docs/SKILL.md").resolve()
    destination = create("sample_gather", "thead-ppu", repo)
    assert not (destination / "skills").exists()
    assert not (destination / "reports/_platform").exists()
    assert not (destination / "OPERATOR.md").exists()
    profile = destination / "reports/thead/thead-ppu"
    public = (destination / "README.md").read_text()
    assert public.count("[thead-ppu · 开发中]") == len(ITEMS)
    for section in SECTIONS:
        assert (destination / f"reports/{section}.md").is_file()
        assert f"(reports/thead/thead-ppu/{section}.md)" in public
        text = (profile / f"{section}.md").read_text()
        assert "sample_gather" in text and "thead-ppu" in text
        assert "|" in text and "未" in text
    for path in destination.rglob("*.md"):
        assert not re.search(r"{{(operator|profile|family)}}", path.read_text())
    result = check_operator_docs("sample_gather", "thead-ppu", repo)
    assert result["draft"] and not result["errors"], result
    assert len(result["missing_items"]) == 11


def test_profile_handwritten_content_survives_delivery_and_regeneration(repo):
    destination = create("sample_gather", "thead-ppu", repo)
    folder = destination / "reports/thead/thead-ppu"
    page = folder / "accuracy.md"
    page.write_text(page.read_text() + "\n## Measured\n\nSentinel detail\n")
    op_path = destination / "manifest.yaml"
    op = yaml.safe_load(op_path.read_text())
    op.pop("delivery_status")
    op["platforms"] = {"thead": {"profiles": ["thead-ppu"]}}
    op_path.write_text(yaml.safe_dump(op))
    meta_path = repo / "configs/operator_catalog.yaml"
    meta = yaml.safe_load(meta_path.read_text())
    meta["operator_order"] = [op["name"]]
    meta_path.write_text(yaml.safe_dump(meta))
    with pytest.raises(ValueError, match="Draft profile"):
        aggregate(repo)
    manifest = folder / "manifest.yaml"
    data = yaml.safe_load(manifest.read_text())
    data.pop("delivery_status")
    data["evidence"] = {"level": "C0", "profile": "thead-ppu"}
    data["summary"]["accuracy"] = {"value": "scope only", "source": {
        "path": str(page.relative_to(repo)), "profile": "thead-ppu", "locator": "Measured"}}
    manifest.write_text(yaml.safe_dump(data))
    expected = outputs(repo)
    for path, text in expected.items():
        path.write_text(text)
    assert outputs(repo) == expected
    assert page.read_text().count("Sentinel detail") == 1
    assert "[查看跨平台精度对照](../../accuracy.md)" in page.read_text()
    assert "查阅历史" not in page.read_text()
    assert "scope only" in (destination / "README.md").read_text()
    assert "· 开发中]" not in (destination / "README.md").read_text()
    assert not check_operator_docs("sample_gather", "thead-ppu", repo)["errors"]
