#!/usr/bin/env python3
"""Read-only operator/profile documentation preflight. Never runs device code."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from urllib.parse import unquote

import yaml

if __package__:
    from . import evidence_schema, operator_reports
else:
    import evidence_schema
    import operator_reports

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = operator_reports.SUMMARY
PAGES = ("README", "development", "accuracy", "performance", "test-report", "e2e")
PLACEHOLDER = ("未登记", "待填写", "未执行", "TODO", "待补充", "待核实")


def check_operator_docs(operator: str, profile: str, root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    result = dict(operator=operator, profile=profile, family=None, status="error",
                  draft=False, errors=[], gaps=[], missing_items=[])
    errors, gaps = result["errors"], result["gaps"]
    if not re.fullmatch(r"[a-z_][a-z_0-9]*", operator) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", profile):
        errors.append("operator/profile 名称非法，请提供目录标识和已存在的设备 profile")
        return result

    def read(path):
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError("路径越界")
            value = yaml.safe_load(resolved.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("内容必须为 YAML 映射")
            return value
        except (OSError, ValueError, yaml.YAMLError) as exc:
            errors.append(f"{path.relative_to(root)}: {exc}")
            return {}

    device = read(root / "configs/devices" / f"{profile}.yaml")
    family = device.get("vendor")
    if device.get("name") != profile or family not in {f[0] for f in operator_reports.FAMILIES}:
        errors.append("设备 profile 的 name/vendor 与请求不一致或未填写")
        return result
    result["family"] = family
    lock_path = root / "configs/env" / f"{profile}.lock.yaml"
    if lock_path.exists():
        lock = read(lock_path)
        if lock.get("name") != profile or lock.get("family") != family:
            errors.append("环境锁 name/family 与设备 profile 不一致")
    else:
        gaps.append(f"补充环境锁 configs/env/{profile}.lock.yaml")
    base = root / "ops" / operator
    op = read(base / "manifest.yaml")
    if (op.get("name"), op.get("directory")) != (operator, operator):
        errors.append("算子 manifest 的 name/directory 必须与目标目录一致")
    folder = base / "reports" / family / profile
    manifest_path = folder / "manifest.yaml"
    data = read(manifest_path)
    if (data.get("operator"), data.get("family"), data.get("profile")) != (operator, family, profile):
        errors.append("平台 manifest 的 operator/family/profile 必须与目标一致")
    draft = op.get("delivery_status") == "in-development" or data.get("delivery_status") == "in-development"
    result["draft"] = draft
    for name in PAGES:
        page = folder / f"{name}.md"
        if not page.resolve().is_relative_to(root) or not page.is_file():
            errors.append(f"缺少平台分册 {page.relative_to(root)}，请从平台模板补齐")
    platforms = op.get("platforms", {})
    platform = platforms.get(family, {}) if isinstance(platforms, dict) else {}
    declared = platform.get("profiles", []) if isinstance(platform, dict) else []
    registered = isinstance(declared, list) and profile in declared
    if not registered:
        (gaps if draft else errors).append(f"尚未在 ops/{operator}/manifest.yaml 的 platforms.{family}.profiles 登记 {profile}")

    def source_file(relative, label, *, record=None):
        raw = relative.split("#", 1)[0] if isinstance(relative, str) else relative
        target, norm, error = evidence_schema.resolve_repo_file(root, raw)
        if error:
            errors.append(f"{label}: 来源{error}，请填写现存仓库相对文件路径")
            return
        if target.name == "manifest.yaml":
            errors.append(f"{label}: 来源不得自引用平台 manifest，请关联实际报告或原始记录")
        parts = Path(norm).parts
        if parts[:2] == ("configs", "devices") and Path(norm).name != f"{profile}.yaml":
            errors.append(f"{label}: 设备来源属于其他 profile")
        if parts[:2] == ("configs", "env") and Path(norm).name != f"{profile}.lock.yaml":
            errors.append(f"{label}: 环境锁来源属于其他 profile")
        if "reports" in parts:
            index = parts.index("reports")
            if len(parts) > index + 3 and parts[index + 1] in {f[0] for f in operator_reports.FAMILIES}:
                if parts[index + 1:index + 3] != (family, profile):
                    errors.append(f"{label}: 来源路径属于其他 family/profile，请引用 {family}/{profile}")
        if target.suffix == ".json":
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and (payload.get("profile") is not None or
                        (record or {}).get("level") in evidence_schema.C2_LEVELS):
                    _, problem = evidence_schema.effective_profile(root, target, norm, payload,
                        want_profile=profile, redecide_rel=(record or {}).get("redecide"))
                    if problem:
                        errors.append(f"{label}: {problem}")
            except (OSError, ValueError) as exc:
                errors.append(f"{label}: JSON 来源不可解析 {exc}")

    evidence = data.get("evidence")
    if evidence is None and draft:
        gaps.append("开发草稿尚无 evidence，完成真实验证后登记等级与来源")
    else:
        records, problems = evidence_schema.family_records(
            {"profiles": [profile], "evidence": evidence}, where=str(manifest_path.relative_to(root)))
        errors.extend(problems)
        for record in records:
            if record["level"] in evidence_schema.CONSUMER_LEVELS and not record.get("basis"):
                errors.append("consumer 证据缺 basis，请填写实际消费者和范围")
            if record["level"] in evidence_schema.C2_LEVELS and not record.get("report"):
                errors.append("C2 证据缺 report，请关联真实引擎报告")
            if record.get("report"):
                source_file(record["report"], "evidence.report", record=record)
            if not evidence_schema.review_word_known(record):
                errors.append("evidence.status 为未知审阅状态")

    summaries = data.get("summary", {})
    if not isinstance(summaries, dict):
        errors.append("summary 必须为映射")
        summaries = {}
    unknown = set(summaries) - {item[0] for item in operator_reports.ITEMS}
    if unknown:
        errors.append(f"summary 包含未知项目 {sorted(unknown)}")
    for key in SUMMARY:
        item = summaries.get(key, {})
        if not isinstance(item, dict):
            errors.append(f"summary.{key} 必须为包含 value/source 的映射")
            continue
        value = item.get("value")
        missing = not isinstance(value, str) or not value.strip() or any(word in value for word in PLACEHOLDER)
        if missing:
            result["missing_items"].append(key)
            gaps.append(f"补充 summary.{key}.value 的本 profile 实际范围或结论及来源")
        source = item.get("source")
        if source is None:
            if not missing:
                errors.append(f"summary.{key}: 有真实结论但缺 source，请填写 path/profile")
            continue
        if not isinstance(source, dict) or source.get("profile") != profile:
            errors.append(f"summary.{key}: source.profile 必须为 {profile}")
            continue
        source_file(source.get("path"), f"summary.{key}")

    for name in PAGES:
        page = folder / f"{name}.md"
        if not page.resolve().is_relative_to(root) or not page.is_file():
            continue
        try:
            text = page.read_text(encoding="utf-8")
            for angle, plain in re.findall(r'\[[^\]]*\]\((?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)', text):
                href = angle or plain
                if href.startswith(("https://", "http://", "mailto:", "#")):
                    continue
                relative = unquote(href.split("#", 1)[0])
                if Path(relative).is_absolute():
                    errors.append(f"{page.relative_to(root)}: 本地链接不得使用绝对路径 {href}")
                    continue
                target = (page.parent / relative).resolve()
                if not target.is_relative_to(root) or not target.exists():
                    errors.append(f"{page.relative_to(root)}: 本地链接不存在或越界 {href}")
        except (OSError, UnicodeError) as exc:
            errors.append(f"{page.relative_to(root)}: 无法读取 {exc}")
    result["status"] = "error" if errors else "draft" if draft else "incomplete" if gaps else "passed"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    result = check_operator_docs(args.operator, args.profile)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result["errors"] or (args.strict and (result["draft"] or result["gaps"]))))


if __name__ == "__main__":
    raise SystemExit(main())
