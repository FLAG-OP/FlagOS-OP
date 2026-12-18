"""Delivery states must not turn source availability into device acceptance."""
import importlib.util
from pathlib import Path
import re

import yaml

MODULE = Path(__file__).resolve().parents[2] / "scripts/delivery_matrix.py"
SPEC = importlib.util.spec_from_file_location("delivery_matrix", MODULE)
matrix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(matrix)


def test_snapshot_identity_and_six_platform_coverage():
    ledger = matrix.load_snapshot("ledger.json")
    rows = ledger["operators"]
    assert len(rows) == len({r["operator"] for r in rows}) == 225
    assert {r["priority"] for r in rows} == {"P0", "P1", "P2"}
    assert len({r["group"] for r in rows}) == 4
    assert len(matrix.matrix_rows({})) * len(matrix.FAMILIES) == 1350
    assert all(set(row) == {"id", "operator", "group", "priority", "directory", "source_row"} for row in rows)


def test_precedence_and_profiles_have_independent_links():
    ledger = {"operators": [{"id": 1, "operator": "aten.foo", "directory": "foo", "group": "dense", "priority": "P0"}]}
    upstream = {"operators": {"aten.foo": {"implementation_url": "https://example.test/fixed-source"}}}
    tasks = {"tasks": [{"number": 12, "url": "https://example.test/pr/12", "families": ["ascend", "thead"], "operators": ["foo"]}]}
    catalog = {"operators": [{"name": "foo", "platforms": {"ascend": {"evidence": [{"profile": "ascend910"}, {"profile": "ascend910-c2-vllm"}]}}}]}
    cells = matrix.matrix_rows(catalog, ledger, upstream, tasks)[0]["cells"]
    assert cells["ascend"]["status"] == "已开发"
    assert len(cells["ascend"]["links"]) == 2
    assert cells["ascend"]["links"][0]["url"].startswith("foo/reports/ascend/")
    assert cells["thead"]["status"] == "正在开发"
    assert cells["kunlunxin"]["status"] == "已有支持"
    assert matrix.matrix_rows({}, ledger, {"operators": {}}, {"tasks": []})[0]["cells"]["ascend"]["status"] == "未开发"


def test_static_upstream_is_pinned_and_exact():
    upstream = matrix.load_snapshot("upstream.json")
    assert upstream["commit"] == "6ed2f39071ef85db26b7e64f0652a162f434959c"
    assert upstream["operators"]
    for name, source in upstream["operators"].items():
        for entry in source["overloads"]:
            assert entry["schema"].split(".")[0] == name.replace("aten.", "aten::")
            for key in ("implementation_url", "registration_url", "export_url"):
                assert upstream["commit"] in entry[key]


def test_ledger_rows_have_three_identifying_columns_and_six_platforms():
    from scripts.operator_reports import aggregate

    rows = [line for line in matrix.render_matrix(aggregate()).splitlines()
            if re.match(r"^\| \d+ \| ", line)]
    assert len(rows) == len(matrix.load_snapshot("ledger.json")["operators"])
    for row in rows:
        assert len(row.split("|")[1:-1]) == len(matrix.FAMILIES) + 3, row


def test_render_has_all_rows_and_discloses_source_only_status():
    result = matrix.render_matrix({})
    assert "1350" in result
    assert "尚不承诺该设备已实测或本包提供注入" in result
    for row in matrix.load_snapshot("ledger.json")["operators"]:
        assert f"`{row['operator']}`" in result


def test_delivered_links_resolve_to_modular_platform_reports():
    root = MODULE.parents[1]
    catalog = yaml.safe_load((root / "ops/catalog.yaml").read_text())
    rows = matrix.matrix_rows(catalog)
    for row in rows:
        for cell in row["cells"].values():
            if cell["status"] == "已开发":
                assert cell["links"]
                for link in cell["links"]:
                    assert (root / "ops" / link["url"]).is_file(), link["url"]


def test_active_work_is_platform_scoped_and_management_work_excluded():
    tasks = matrix.load_snapshot("tasks.json")["tasks"]
    assert len(tasks) == len({t["number"] for t in tasks})
    assert not {50, 71} & {t["number"] for t in tasks}
    assert all(set(t["families"]) <= set(matrix.FAMILIES) for t in tasks)
    assert all(t["operators"] for t in tasks)


def test_documentation_inventory_distinguishes_installation_candidates():
    from scripts.build_ops_index import render_documentation
    from scripts.operator_reports import aggregate

    root = MODULE.parents[1]
    spec = yaml.safe_load((root / "configs/release/candidates.yaml").read_text())
    text = render_documentation(aggregate(root), root)
    marker = " · [安装候选](../docs/release.md)"
    assert text.count(marker) == sum(len(s["operators"]) for s in spec["profiles"].values())
    from scripts.release_manifest import candidate_manifest
    entries = candidate_manifest(root)["entries"]
    for entry in entries:
        source = entry["source"].removeprefix("ops/").removesuffix("manifest.yaml")
        assert f"({source}README.md)" + marker in text
    assert text.count(" · [补充证据]") == sum(len(e["source_records"]) - 1 for e in entries)
    assert "(linear/reports/ascend/ascend910-c2-vllm/README.md)" + marker + "（ascend910）" in text


def test_primary_pr_preferred_and_all_followups_retained():
    ledger = {"operators": [{"id": 1, "operator": "aten.gelu", "directory": "gelu", "group": "dense", "priority": "P0"}]}
    tasks = {"tasks": [
        {"number": 84, "url": "https://example.test/84", "priority": 30, "families": ["kunlunxin"], "operators": ["gelu"]},
        {"number": 68, "url": "https://example.test/68", "priority": 1, "families": ["kunlunxin"], "operators": ["gelu"]},
        {"number": 64, "url": "https://example.test/64", "priority": 50, "families": ["kunlunxin"], "operators": ["gelu"]},
    ]}
    cell = matrix.matrix_rows({}, ledger, {"operators": {}}, tasks)[0]["cells"]["kunlunxin"]
    assert cell["links"] == [{"label": "#68", "url": "https://example.test/68"}]
    rendered = matrix.render_tasks({})
    for number in (84, 77, 68, 64, 82, 35, 53, 58, 40):
        assert f"[#{number}]" in rendered
    assert "| Issue |" in rendered


def test_pinned_aliases_and_inplace_sources_have_definition_locations():
    upstream = matrix.load_snapshot("upstream.json")["operators"]
    for name in ("aten.__and__", "aten.add_", "aten.mul_", "aten.copy_"):
        assert name in upstream
    for entry in upstream.values():
        for overload in entry["overloads"]:
            assert "#L" in overload["implementation_url"]
    # torch.spmm is torch.mm's alias. The sparse CSR interface used by this
    # project is a distinct schema; dense mm source is insufficient proof.
    assert "torch.spmm" not in upstream


def test_group_navigation_and_operator_directory_links():
    root = MODULE.parents[1]
    catalog = yaml.safe_load((root / "ops/catalog.yaml").read_text())
    rendered = matrix.render_matrix(catalog)
    assert "[稠密计算与基础算子](#delivery-group-" in rendered
    assert "[模型" not in rendered
    assert "[`aten.embedding`](embedding/README.md)" in rendered
    assert "分组进展按算子 × 平台单元格统计" in rendered
