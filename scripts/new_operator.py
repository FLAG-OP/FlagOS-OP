#!/usr/bin/env python3
"""Create an unaccepted operator or add an isolated pending platform workspace."""
from __future__ import annotations

import argparse
import keyword
import os
from pathlib import Path
import re
import shutil
import tempfile

import yaml

if __package__:
    from .operator_reports import BEGIN, END, FAMILIES, ITEMS
else:
    from operator_reports import BEGIN, END, FAMILIES, ITEMS

ROOT = Path(__file__).resolve().parents[1]


def draft_navigation(text, page, folder, family, profile):
    """Point every pending cell to the matching editable profile report."""
    head, block = text.split(BEGIN, 1)
    _, tail = block.split(END, 1)
    lines = [BEGIN, "## 六平台交付范围", "",
             "本环境处于开发中，尚未登记交付。点击对应项目填写分册。", "",
             "| 验收项目 | " + " | ".join(label for _, label in FAMILIES) + " |",
             "|" + "---|" * (len(FAMILIES) + 1)]
    for _, label, destination in ITEMS:
        if page.parent.name == "reports" and destination not in (page.stem, "README", "e2e"):
            continue
        target = os.path.relpath(folder / (destination + ".md"), page.parent)
        cells = [f"[{profile} · 开发中]({target})" if family == key else "待开发"
                 for key, _ in FAMILIES]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    return head + "\n".join([*lines, END]) + tail


def create(operator, profile, root=ROOT):
    root = root.resolve()
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", operator) or keyword.iskeyword(operator):
        raise ValueError("operator must be a lowercase Python identifier")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", profile):
        raise ValueError("invalid profile identifier")
    device = root / "configs/devices" / f"{profile}.yaml"
    if not device.is_file():
        raise ValueError(f"unknown device profile: {profile}")
    meta = yaml.safe_load((root / "configs/operator_catalog.yaml").read_text())
    families = [name for name, value in meta["platform_families"].items()
                if profile in value.get("current_profiles", [])]
    if len(families) != 1:
        raise ValueError("profile must belong to exactly one catalog platform family")
    family = families[0]
    base = root / "ops" / operator
    new = not base.exists()
    if base.is_symlink():
        raise ValueError("operator destination cannot be a symlink")
    if not new:
        manifest = base / "manifest.yaml"
        if not manifest.is_file():
            raise ValueError("existing operator has no manifest; refusing to overwrite")
        op = yaml.safe_load(manifest.read_text())
        if op.get("name") != operator:
            raise ValueError("existing operator identity mismatch")
        if any(profile in p.get("profiles", []) for p in op.get("platforms", {}).values()):
            raise ValueError("profile already delivered for this operator")
    destination = base if new else base / "reports" / family / profile
    if not new and (destination.exists() or destination.is_symlink()):
        raise ValueError("profile workspace already exists")
    if not destination.resolve().is_relative_to((root / "ops").resolve()):
        raise ValueError("profile destination escapes ops")
    template = root / "templates/operator"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".operator-scaffold-", dir=destination.parent) as temp:
        stage = Path(temp) / "workspace"
        if new:
            shutil.copytree(template, stage, ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "skills", "_platform"))
            (stage / "OPERATOR.md").replace(stage / "README.md")
            folder = stage / "reports" / family / profile
        else:
            folder = stage
        shutil.copytree(template / "reports/_platform", folder)
        (folder / "evidence").mkdir(exist_ok=True)
        for path in stage.rglob("*"):
            if not path.is_file():
                continue
            try:
                text = path.read_text()
            except UnicodeError:
                continue
            text = (text.replace("{{operator}}", operator).replace("{{family}}", family)
                    .replace("{{profile}}", profile).replace("my_op", operator)
                    .replace("myop_", operator + "_"))
            if path.suffix == ".md" and "<!-- operator-reports:begin -->" in text:
                text = draft_navigation(text, path, folder, family, profile)
            path.write_text(text)
        if new:
            op = yaml.safe_load((stage / "manifest.yaml").read_text())
            op.update(name=operator, directory=operator, delivery_status="in-development", platforms={})
            (stage / "manifest.yaml").write_text(yaml.safe_dump(op, allow_unicode=True, sort_keys=False))
        record = yaml.safe_load((folder / "manifest.yaml").read_text())
        record.update(operator=operator, family=family, profile=profile, delivery_status="in-development")
        record.pop("evidence", None)
        (folder / "manifest.yaml").write_text(yaml.safe_dump(record, allow_unicode=True, sort_keys=False))
        if destination.exists():
            raise ValueError("destination appeared during generation; refusing to overwrite")
        stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()
    try:
        destination = create(args.operator, args.profile)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.exit(2, f"Scaffold not created: {exc}\n")
    print(f"Created pending workspace: {destination}")
    print(f"Check documentation: python3 scripts/check_operator_docs.py "
          f"--operator {args.operator} --profile {args.profile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
