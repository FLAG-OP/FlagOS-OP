#!/usr/bin/env python3
"""Validate ops/catalog.yaml and generate ops/README.md.

The catalog is the scalable inventory source for a growing operator/platform
matrix. The generated README is checked in for direct GitHub browsing.

Evidence validation scope（#38 意见 6 / 协调 issue #41）: this script only
performs a **structural/path check** — level enum membership, required
evidence.report presence, and that referenced report files exist in the
tree. It does NOT verify report contents, rerun experiments, or replace CI
/ reviewer verification of the claims inside those reports. Keep the
checks complementary to #41 rather than duplicating its semantics.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

# 与 evidence_check 同源：等级 / 逐 profile 记录 / 派生汇总只认一套口径
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evidence_schema import (  # noqa: E402  （脚本/包两种运行方式）
    C2_LEVELS,
    LEVEL_RANK,
    VALID_LEVELS,
    family_records,
    operator_top_level,
    records_map,
)


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "ops" / "catalog.yaml"
OUTPUT_PATH = ROOT / "ops" / "README.md"
EXPECTED_SCHEMA = 1
VALID_PLATFORM_STATUSES = {"partial", "planned"}
VALID_GROUP_KINDS = {"core", "foundation"}


def load_catalog(path: Path = CATALOG_PATH) -> dict:
    return yaml.safe_load(path.read_text())


def _require_mapping(value, name: str) -> dict:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{name} must be a non-empty mapping")
    return value


def _validate_evidence(op_name: str, family: str, platform: dict,
                       root: Path) -> None:
    """校验 platforms.<family>.evidence（issue #41 + 复审意见 3）。

    形态/等级/归属口径与 ``scripts.evidence_check.py`` 同源（读
    ``scripts.evidence_schema.family_records``，不在本文件另写一套）：

      - list: 逐 profile 记录——同一 family 下不同 profile 各自带
        level/report/status，不共享未经区分的等级（「算子 + profile」
        最小证据单位）；
      - dict: 旧的单条 family 级记录，兼容读取；含 ``profiles`` 键的
        嵌套形态已停用；
      - C2 / C2-routing-boundary 必须提供 evidence.report 且路径存在。

    仅结构性/路径检查（见模块 docstring）: 不解读报告内容、不重跑实验、
    不替代 CI 与审阅复核。
    """
    where = f"operator {op_name}/{family}"
    records, errors = family_records(platform, where=where)
    if errors:
        raise ValueError(errors[0])
    profiles = platform.get("profiles") or []
    for record in records:
        level = record.get("level")
        report = record.get("report")
        profile = record.get("profile")
        if profile is not None and profile not in profiles:
            raise ValueError(
                f"{where}.evidence.profile {profile!r} outside "
                f"platform profiles {profiles}")
        if level in C2_LEVELS and not report:
            raise ValueError(
                f"{where} evidence.level={level} requires "
                "evidence.report (真实引擎证据必须可追溯)")
        if report is not None:
            if not isinstance(report, str) or not report:
                raise ValueError(
                    f"{where}.evidence.report must be a non-empty string")
            if not (root / report).is_file():
                raise ValueError(
                    f"{where}.evidence.report does not "
                    f"exist: {report}")


def inventory(root: Path = ROOT) -> set[str]:
    """Exclude explicit drafts only. A directory missing metadata must still fail."""
    result = set()
    for path in (root / "ops").iterdir():
        if not path.is_dir() or path.name == "__pycache__":
            continue
        manifest = path / "manifest.yaml"
        if manifest.is_file() and load_catalog(manifest).get("delivery_status") == "in-development":
            continue
        result.add(path.name)
    return result


def validate_catalog(catalog: dict, root: Path = ROOT) -> None:
    """Validate schema, filesystem links, and incremental coverage semantics."""
    if catalog.get("schema") != EXPECTED_SCHEMA:
        raise ValueError(f"ops/catalog.yaml schema must be {EXPECTED_SCHEMA}")

    families = _require_mapping(catalog.get("platform_families"), "platform_families")
    groups = _require_mapping(catalog.get("operator_groups"), "operator_groups")
    operators = catalog.get("operators")
    if not isinstance(operators, list) or not operators:
        raise ValueError("operators must be a non-empty list")

    expected_count = catalog.get("target_scope", {}).get("vendor_family_count")
    if expected_count != len(families):
        raise ValueError(
            "target_scope.vendor_family_count must equal "
            f"{len(families)}, got {expected_count!r}"
        )

    ranks: set[int] = set()
    for group, meta in groups.items():
        if meta.get("kind") not in VALID_GROUP_KINDS:
            raise ValueError(f"operator group {group} has unknown kind")
        rank = meta.get("rank")
        if not isinstance(rank, int):
            raise ValueError(f"operator group {group} lacks integer rank")
        if rank in ranks:
            raise ValueError("operator group ranks must be unique")
        ranks.add(rank)
        for field in ("title", "description"):
            if not isinstance(meta.get(field), str) or not meta[field]:
                raise ValueError(f"operator group {group} lacks {field}")

    family_counts: Counter[str] = Counter()
    for family, meta in families.items():
        if meta.get("status") not in VALID_PLATFORM_STATUSES:
            raise ValueError(
                f"unknown status for platform {family}: {meta.get('status')!r}"
            )
        if not isinstance(meta.get("display_name"), str) or not meta["display_name"]:
            raise ValueError(f"platform {family} lacks display_name")
        profiles = meta.get("current_profiles")
        if not isinstance(profiles, list):
            raise ValueError(f"platform {family} current_profiles must be a list")
        for profile in profiles:
            if not (root / "configs" / "devices" / f"{profile}.yaml").is_file():
                raise ValueError(
                    f"platform {family} profile has no configs/devices/{profile}.yaml"
                )
        if meta["status"] == "planned" and profiles:
            raise ValueError(f"planned platform {family} cannot declare profiles")

    names: set[str] = set()
    directories: set[str] = set()
    used_groups: set[str] = set()
    for op in operators:
        name = op.get("name")
        directory = op.get("directory")
        group = op.get("group")
        if not isinstance(name, str) or not name:
            raise ValueError("every operator needs a name")
        if name in names:
            raise ValueError(f"duplicate operator name: {name}")
        if not isinstance(directory, str) or not directory:
            raise ValueError(f"operator {name} lacks directory")
        if directory in directories:
            raise ValueError(f"duplicate operator directory: {directory}")
        if group not in groups:
            raise ValueError(f"operator {name} has unknown group {group!r}")
        for field in ("purpose", "key_result"):
            if not isinstance(op.get(field), str) or not op[field]:
                raise ValueError(f"operator {name} lacks {field}")
        if not (root / "ops" / directory).is_dir():
            raise ValueError(f"operator directory does not exist: {directory}")

        platforms = _require_mapping(op.get("platforms"), f"{name}.platforms")
        if groups[group]["kind"] == "foundation":
            routes = (
                [op["route"]]
                if op.get("route")
                else [platform.get("route") for platform in platforms.values()]
            )
            if not routes or any(not route for route in routes):
                raise ValueError(
                    f"foundation operator {name} lacks a top-level route "
                    "or a route for every platform"
                )
        derived_records: list[dict] = []
        for family, platform in platforms.items():
            if family not in families:
                raise ValueError(f"operator {name} has unknown family {family!r}")
            if families[family]["status"] == "planned":
                raise ValueError(
                    f"operator {name} declares {family}, but that family is planned"
                )
            profiles = platform.get("profiles")
            if not isinstance(profiles, list) or not profiles:
                raise ValueError(f"operator {name}/{family} lacks profiles")
            family_profiles = set(families[family]["current_profiles"])
            unknown_profiles = sorted(set(profiles) - family_profiles)
            if unknown_profiles:
                raise ValueError(
                    f"operator {name}/{family} has profiles outside its family: "
                    f"{unknown_profiles}"
                )
            family_counts[family] += 1
            _validate_evidence(name, family, platform, root)
            fam_records, _ = family_records(platform, where="catalog")
            derived_records.extend(fam_records)
        declared_top = op.get("evidence")
        if derived_records and declared_top is not None:
            derived_top = operator_top_level(derived_records)
            if derived_top != declared_top:
                raise ValueError(
                    f"operator {name} evidence={declared_top!r} 与 profile "
                    f"记录最高级 {derived_top} 不一致（operator 顶层汇总"
                    f"只能由记录派生，不能独立填写）")
        if len(platforms) > 1:
            operator_dir = root / "ops" / directory
            if not (operator_dir / "PLATFORM.md").is_file():
                raise ValueError(f"multi-platform operator {name} lacks PLATFORM.md")
            if not (operator_dir / "MERGE.md").is_file():
                raise ValueError(f"multi-platform operator {name} lacks MERGE.md")
        names.add(name)
        directories.add(directory)
        used_groups.add(group)

    unused_groups = sorted(set(groups) - used_groups)
    if unused_groups:
        raise ValueError(f"operator groups have no operators: {unused_groups}")
    for family, meta in families.items():
        if meta["status"] == "partial" and family_counts[family] == 0:
            raise ValueError(f"partial platform {family} has no delivered operators")

    for contract_name, contract in catalog.get("registration_contracts", {}).items():
        for field in (
            "title", "scope", "canonical_key", "compatibility_key"
        ):
            if not isinstance(contract.get(field), str) or not contract[field]:
                raise ValueError(f"registration contract {contract_name} lacks {field}")
        if not isinstance(contract.get("registerable_count"), int):
            raise ValueError(
                f"registration contract {contract_name} lacks registerable_count"
            )

    actual_directories = inventory(root)
    missing = sorted(actual_directories - directories)
    if missing:
        raise ValueError(f"operator directories missing from catalog: {missing}")


def _operator_link(op: dict) -> str:
    return f"[{op['name']}]({op['directory']}/)"


def _profile_record(op: dict, family: str, profile: str) -> dict | None:
    """算子在指定 family/profile 上的逐 profile 证据记录（无则 None）。"""
    platform = (op.get("platforms") or {}).get(family)
    if not isinstance(platform, dict):
        return None
    records, _ = family_records(platform, where="catalog")
    record = records_map(records).get(profile)
    return record if isinstance(record, dict) else None


def _profile_level(op: dict, family: str, profile: str) -> str | None:
    """算子在指定 family/profile 上的证据等级（无记录时 None）。"""
    record = _profile_record(op, family, profile)
    level = record.get("level") if record is not None else None
    return level if level in VALID_LEVELS else None


def _profile_labels(op: dict, family: str, profiles: list) -> list[str]:
    """`<profile> <level>[·<status>]`；status 是维护者审阅状态轴。"""
    labels = []
    for profile in profiles:
        record = _profile_record(op, family, profile)
        level = record.get("level") if record is not None else None
        if level not in VALID_LEVELS:
            labels.append(str(profile))
            continue
        text = f"{profile} {level}"
        status = record.get("status")
        if isinstance(status, str) and status.strip():
            text = f"{text}·{status}"
        labels.append(text)
    return labels


def _evidence_cell(op: dict) -> str:
    """证据列：顶层汇总 + 按 profile 的等级明细（按 profile 展示）。"""
    top = op.get("evidence") or "—"
    by_level: dict[str, list[str]] = {}
    ordered: list[tuple[str, str]] = []
    for family, platform in (op.get("platforms") or {}).items():
        if not isinstance(platform, dict):
            continue
        for profile in platform.get("profiles") or []:
            level = _profile_level(op, family, profile)
            if level is None:
                continue
            ordered.append((level, profile))
            by_level.setdefault(level, []).append(profile)
    if not ordered:
        return top
    if set(by_level) == {top}:
        return f"{top}（{' · '.join(p for _, p in ordered)}）"
    segs = [
        f"{level}（{' · '.join(by_level[level])}）"
        for level in sorted(
            by_level, key=lambda lv: -LEVEL_RANK[lv])
    ]
    return " / ".join(segs)


def _platform_summary(catalog: dict) -> list[str]:
    counts = Counter(
        family
        for op in catalog["operators"]
        for family in op["platforms"]
    )
    lines = [
        "| 目标平台 | 当前状态 | 已登记算子 | 当前 profile / 型号 |",
        "|---|---|---:|---|",
    ]
    for family, meta in catalog["platform_families"].items():
        profiles = [f"`{item}`" for item in meta.get("current_profiles", [])]
        variants = meta.get("known_variants", [])
        if variants:
            profiles.append("计划覆盖：" + " / ".join(variants))
        if not profiles:
            profiles = ["待首个交付算子确定"]
        status = "部分交付" if meta["status"] == "partial" else "规划中"
        lines.append(
            f"| {meta['display_name']}（`{family}`） | {status} | "
            f"{counts[family]} | {' · '.join(profiles)} |"
        )
    return lines


def _core_rows(catalog: dict) -> list[str]:
    families = catalog["platform_families"]
    rows = []
    for op in catalog["operators"]:
        if catalog["operator_groups"][op["group"]]["kind"] != "core":
            continue
        platforms = " · ".join(
            f"{families[family]['display_name']}"
            f"（{' / '.join(_profile_labels(op, family, platform['profiles']))}）"
            for family, platform in op["platforms"].items()
        )
        rows.append(
            f"| {_operator_link(op)} | {op['purpose']} | {platforms} | "
            f"{_evidence_cell(op)} | {op['key_result']} |"
        )
    return rows


def _foundation_rows(catalog: dict, group: str) -> list[str]:
    rows = []
    for op in catalog["operators"]:
        if op["group"] != group:
            continue
        routes = []
        for platform in op["platforms"].values():
            route = platform.get("route") or op.get("route")
            if route and route not in routes:
                routes.append(route)
        route = " / ".join(routes) or "—"
        rows.append(
            f"| {_operator_link(op)} | {op['purpose']} | {route} | "
            f"{_evidence_cell(op)} | {op['key_result']} |"
        )
    return rows


def render_index(catalog: dict) -> str:
    from scripts.delivery_matrix import render_matrix
    return "\n".join([
        "# 算子开发与交付总览",
        "",
        "<!-- Generated by scripts/build_ops_index.py. -->",
        "",
        "[安装与使用](../docs/installation.md) · [候选版本清单](../docs/release.md) · "
        "[实现与证据](IMPLEMENTATIONS.md) · [在研任务](TRACKING.md) · "
        "[文档缺项](DOCUMENTATION.md) · "
        "[开发模板](../templates/operator/README.md) · [维护指南](../docs/operator-catalog.md)",
        "",
        "点击算子名查看公共契约和各项结果，点击平台状态查看详细报告、在研任务或上游实现。"
        "同型号的不同软件栈分开列出。燧原 GCU 暂按系列汇总，具体型号在环境记录中区分。",
        "",
        render_matrix(catalog).strip(),
        "",
        "## 主线已登记环境",
        "",
        *_platform_summary(catalog),
        "",
    ])


def render_documentation(catalog: dict, root=ROOT) -> str:
    from scripts.check_operator_docs import SUMMARY, check_operator_docs
    from scripts.operator_reports import FAMILIES, ITEMS, candidate_sources

    labels = {key: label for key, label, _ in ITEMS}
    candidates = candidate_sources(root, catalog)
    counts = Counter()
    rows = []
    environments = 0
    for op in catalog["operators"]:
        name = op["directory"]
        cells = [f"[`{name}`]({name}/README.md)"]
        for family, _ in FAMILIES:
            refs = []
            for profile in op["platforms"].get(family, {}).get("profiles", []):
                result = check_operator_docs(name, profile, root)
                if result["errors"]:
                    raise ValueError(f"{name}/{profile}: " + " | ".join(result["errors"]))
                missing = result["missing_items"]
                counts.update(missing)
                environments += 1
                link = f"[{profile}]({name}/reports/{family}/{profile}/README.md)"
                if (name, profile) in candidates:
                    target, primary = candidates[name, profile]
                    tag = "安装候选" if primary else "补充证据"
                    link += f" · [{tag}](../docs/release.md)"
                    if target != profile:
                        link += f"（{target}）"
                refs.append(link + "<br>" + ("、".join(labels[k] for k in missing) or "摘要已齐"))
            cells.append("<br><br>".join(refs) or "—")
        rows.append("| " + " | ".join(cells) + " |")
    total = environments * len(SUMMARY)
    return "\n".join([
        "# 分环境文档缺项", "",
        "[交付总表](README.md) · [报告模板](../templates/operator/reports/_platform/README.md) · "
        "[文档构建 Skill](../templates/operator/skills/flagos-op-docs/SKILL.md)", "",
        f"共 {environments} 套算子环境记录，每套核对 {len(SUMMARY)} 项摘要。"
        f"已有 {total - sum(counts.values())} 项带来源摘要，另有 {sum(counts.values())} 项待登记。"
        "下表只统计文档完整度。历史报告可能已有结果，补录前请先核对同一环境的原件。"
        "不适用项可填写原因并附依据。缺摘要不能推断测试失败或未开发。", "",
        "| 摘要项目 | " + " | ".join(labels[k] for k in SUMMARY) + " |",
        "|" + "---|" * (len(SUMMARY) + 1),
        "| 待登记数 | " + " | ".join(str(counts[k]) for k in SUMMARY) + " |", "",
        "| 算子 | " + " | ".join(label for _, label in FAMILIES) + " |",
        "|" + "---|" * (len(FAMILIES) + 1), *rows, "",
        "运行 `python3 scripts/check_operator_docs.py --operator <op> --profile <profile>` 获取逐项提示。"
        "在对应环境 manifest 补齐来源后运行 `python3 scripts/build_ops_index.py` 刷新本页。", "",
    ])


def render_implementations(catalog: dict) -> str:
    groups = catalog["operator_groups"]
    lines = [
        "# 主线实现与证据索引",
        "",
        "<!-- Generated by scripts/build_ops_index.py. -->",
        "",
        "[返回交付总览](README.md) · [查看安装范围](../docs/release.md)",
        "",
        "下表按实现用途分组。C1 只覆盖最小消费者，C2 需核对实际引擎和命中范围，"
        "C2-routing-boundary 表示已确认路由边界。每项的审阅状态和原始记录见算子页。",
        "",
    ]

    ranked = sorted(groups.items(), key=lambda item: (item[1]["rank"], item[0]))
    core_groups = [(name, meta) for name, meta in ranked if meta["kind"] == "core"]
    foundation_groups = [
        (name, meta) for name, meta in ranked if meta["kind"] == "foundation"
    ]

    for name, meta in core_groups:
        lines.extend([
            f"## {meta['title']}",
            "",
            meta["description"].strip(),
            "",
            "| 算子 | 作用 | 平台 | 证据 | 关键结论 |",
            "|---|---|---|---|---|",
            *_core_rows(catalog),
            "",
        ])

    if foundation_groups:
        lines.extend([
            "## 基础 ATen 算子",
            "",
            "这些算子主要验证基础语义、执行链路和 A1 注册；应用消费者证据按报告标注为 mini consumer 或真实引擎。",
            "它们不一定以性能提升为首要目标，因此按用途分组，避免和核心计算",
            "算子混在同一张长表里。",
            "",
        ])
    for name, meta in foundation_groups:
        lines.extend([
            f"### {meta['title']}",
            "",
            meta["description"].strip(),
            "",
            "| 算子 | 作用 | 交付路线 | 证据 | 关键结论 |",
            "|---|---|---|---|---|",
            *_foundation_rows(catalog, name),
            "",
        ])

    lines.extend([
        "## 平台注册契约",
        "",
        "注册契约按平台族记录，不把某个平台的 dispatch key 推广成全局规则。",
        "",
    ])
    for contract in catalog.get("registration_contracts", {}).values():
        non_registerable = "、".join(
            f"`{name}`"
            for name in contract["non_registerable_operators"]
        )
        lines.extend([
            f"### {contract['title']}",
            "",
            f"适用范围：{contract['scope']}",
            "",
            "```python",
            "register_a1(",
            f"    dispatch_key=\"{contract['canonical_key']}\",",
            "    counter: dict | None = None,",
            "    platform=<explicit-platform>,",
            ")",
            "```",
            "",
            f"- Canonical key：`{contract['canonical_key']}`",
            f"- Compatibility key：`{contract['compatibility_key']}`",
            f"- 可注册算子：{contract['registerable_count']}",
            f"- 不可注册算子：{non_registerable}",
            *[f"- {note}" for note in contract.get("notes", [])],
            "",
        ])

    return "\n".join(lines)


def main() -> int:
    from scripts.delivery_matrix import render_tasks
    from scripts.operator_reports import main as generate_reports

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="check catalog, profile reports, and delivery matrices without writes")
    args = parser.parse_args()
    if generate_reports():
        return 1
    catalog = load_catalog()
    validate_catalog(catalog)
    pages = {
        OUTPUT_PATH: render_index(catalog),
        OUTPUT_PATH.with_name("IMPLEMENTATIONS.md"): render_implementations(catalog),
        OUTPUT_PATH.with_name("TRACKING.md"): render_tasks(catalog),
        OUTPUT_PATH.with_name("DOCUMENTATION.md"): render_documentation(catalog),
    }
    stale = [path for path, text in pages.items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    if args.check and stale:
        print("Run scripts/build_ops_index.py to refresh:", *stale)
        return 1
    for path in stale:
        path.write_text(pages[path], encoding="utf-8")
    print(f"Delivery indexes checked, {len(stale)} updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
