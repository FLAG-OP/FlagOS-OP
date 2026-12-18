from pathlib import Path
import re
import shutil
import pytest

import yaml

from scripts.operator_reports import (
    ROOT, FAMILIES, BEGIN, END, aggregate, approvals, outputs, profile_page, profile_manifest,
    cell_text, historical_content, with_block,
)


def test_manifest_aggregation_matches_catalog():
    original = yaml.safe_load((ROOT / "ops/catalog.yaml").read_text())
    assert aggregate() == original


def test_generated_reports_are_current_and_retain_original_documents():
    for path, expected in outputs().items():
        assert path.read_text() == expected, path
        if BEGIN in expected:
            block = expected.split(BEGIN, 1)[1].split(END, 1)[0]
            rows = [line for line in block.splitlines() if line.startswith("|")]
            assert len(rows) > 2, path
            for row in rows:
                cells = re.split(r"(?<!\\)\|", row)[1:-1]
                assert len(cells) == len(FAMILIES) + 1, (path, row)
                for (family, _), cell in zip(FAMILIES, cells[1:]):
                    for profile, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", cell):
                        page = (path.parent / target).resolve()
                        assert page.is_file(), page
                        assert page.parent.parts[-2:] == (family, profile), (path, target)
    catalog = aggregate()
    for op in catalog["operators"]:
        for name in ("README.md", "REPORT.md", "PLATFORM.md", "MERGE.md",
                     "reports/development.md", "reports/accuracy.md",
                     "reports/performance.md", "reports/test-report.md"):
            rel = f"ops/{op['directory']}/{name}"
            current = (ROOT / rel).read_text()
            assert '<summary>历史开发与验证记录' in current
            assert current.count(BEGIN) == current.count(END) == 1
            header = "| 验收项目 | " + " | ".join(label for _, label in FAMILIES) + " |"
            assert header in current
            assert current.count('<a id="original-report"></a>') == 1
            assert current.startswith("# " + op["name"])


def test_short_summary_does_not_break_the_next_profile_link():
    text = cell_text("**shape** [2, 3] | err<1e-5\n`grad` " + "x" * 100)
    assert text.startswith("shape &#91;2, 3&#93; &#124; err&lt;1e-5 grad ")
    assert text.endswith("…")
    assert not any(char in text for char in ("[", "]", "|", "`", "\n"))


def test_profile_evidence_is_authoritative_and_isolated(tmp_path):
    meta = yaml.safe_load((ROOT / "configs/operator_catalog.yaml").read_text())
    meta["operator_order"] = ["gelu"]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/operator_catalog.yaml").write_text(yaml.safe_dump(meta))
    for path in (ROOT / "ops/gelu").rglob("manifest.yaml"):
        target = tmp_path / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    before = aggregate(tmp_path)
    source = tmp_path / "ops/gelu/reports/thead/thead-ppu-c2/manifest.yaml"
    record = yaml.safe_load(source.read_text())
    record["evidence"]["basis"] = "independent new measurement"
    source.write_text(yaml.safe_dump(record))
    after = aggregate(tmp_path)
    platform = after["operators"][0]["platforms"]["thead"]
    assert next(r for r in platform["evidence"] if r["profile"] == "thead-ppu-c2")["basis"] == "independent new measurement"
    assert after["operators"][0]["platforms"]["ascend"] == before["operators"][0]["platforms"]["ascend"]


def test_release_approval_is_independent_of_evidence_level(tmp_path):
    assert approvals(tmp_path) == set()
    path = tmp_path / "configs/release/approved.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"version":"0.17.0rc1","entries":[{"operator":"gelu","profile":"thead-ppu-c2"}]}')
    with pytest.raises(ValueError, match="approval"):
        approvals(tmp_path)


def test_heading_migration_preserves_code_and_user_notes():
    code = "```bash\n# example\n## another comment\n```\n~~~python\n# user\n~~~\n"
    assert historical_content("# Hello\n" + code + "## Results\n") == "## Hello\n" + code + "### Results\n"
    original = f"# Title\n\n{BEGIN}\nold\n{END}\n\n## Notes\nuntouched"
    assert with_block(original, f"{BEGIN}\nnew\n{END}") == original.replace("old", "new")


def test_profile_page_regeneration_retains_handwritten_results(tmp_path):
    page = tmp_path / "accuracy.md"
    page.write_text(profile_page(page, "accuracy", "first generated summary"))
    page.write_text(page.read_text() + "\n## 人工实测\n\n原始实验数据 0.002\n")
    second = profile_page(page, "accuracy", "new generated summary")
    assert "first generated summary" not in second
    assert "new generated summary" in second
    assert "原始实验数据 0.002" in second
    page.write_text(second)
    assert profile_page(page, "accuracy", "new generated summary") == second


def test_profile_summary_rejects_another_environment_source(tmp_path):
    directory = tmp_path / "ops/gelu/reports/thead/thead-ppu"
    directory.mkdir(parents=True)
    (directory / "manifest.yaml").write_text(yaml.safe_dump({
        "summary": {"accuracy": {"value": "PASS", "source": {
            "profile": "thead-ppu-c2", "path": "wrong.json"}}}}))
    with pytest.raises(ValueError, match="explicitly belong"):
        profile_manifest(tmp_path, {"directory": "gelu"}, "thead", "thead-ppu")


@pytest.mark.parametrize("key", ("level", "environment", "review", "release"))
def test_summary_cannot_override_managed_fields(tmp_path, key):
    directory = tmp_path / "ops/gelu/reports/thead/thead-ppu"
    directory.mkdir(parents=True)
    (directory / "manifest.yaml").write_text(yaml.safe_dump({
        "summary": {key: {"value": "未登记"}}}))
    with pytest.raises(ValueError, match="unknown summary item"):
        profile_manifest(tmp_path, {"directory": "gelu"}, "thead", "thead-ppu")


def test_profile_page_does_not_automatically_link_other_profiles():
    generated = outputs()
    page = ROOT / "ops/embedding/reports/thead/thead-ppu/accuracy.md"
    text = generated[page]
    assert "p800-kunlunxin" not in text
    assert "thead-ppu-c2" not in text
    assert "原始平台分节摘录" not in text
    assert "原始精度分册" not in text
