#!/usr/bin/env python3
"""Aggregate operator manifests and generate profile-scoped report navigation.

Run with --check in CI. Existing experiment files are never rewritten.
"""
from __future__ import annotations

import argparse
from html import escape
import os
import re
from pathlib import Path
from functools import lru_cache

import yaml

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = (
    ("ascend", "昇腾 910C"), ("thead", "真武 810E"),
    ("kunlunxin", "昆仑芯 P800"), ("cambricon", "寒武纪 MLU590"),
    ("biren", "壁仞 166M"), ("enflame", "燧原 GCU"),
)
SECTIONS = {"development": "开发", "accuracy": "精度", "performance": "性能",
            "test-report": "测试", "e2e": "端到端"}
ITEMS = (("environment", "环境与实现", "README"), ("dtype", "dtype", "development"),
         ("shape", "shape / 布局", "development"), ("registration", "注册与分发", "development"),
         ("backward", "前向 / 反向", "development"), ("kernel", "Kernel", "test-report"),
         ("op", "Op", "test-report"), ("framework", "Framework", "test-report"),
         ("golden", "黄金", "accuracy"), ("accuracy", "精度", "accuracy"),
         ("performance", "性能", "performance"), ("e2e", "端到端", "e2e"),
         ("level", "证据等级", "e2e"), ("review", "验收 / 审阅", "README"),
         ("release", "随包发布", "README"))
SUMMARY = tuple(key for key, _, _ in ITEMS if key not in {"environment", "level", "review", "release"})
BEGIN = "<!-- operator-reports:begin -->"
END = "<!-- operator-reports:end -->"


def aggregate(root=ROOT):
    meta = yaml.safe_load((root / "configs/operator_catalog.yaml").read_text())
    names = meta.pop("operator_order")
    operators = []
    for name in names:
        op = yaml.safe_load((root / "ops" / name / "manifest.yaml").read_text())
        if op.get("name") != name or op.get("directory") != name:
            raise ValueError(f"manifest identity mismatch: {name}")
        for family, platform in op["platforms"].items():
            platform["evidence"] = []
            for profile in platform["profiles"]:
                profile_path = root / "ops" / name / "reports" / family / profile / "manifest.yaml"
                record = yaml.safe_load(profile_path.read_text())
                if (record.get("operator"), record.get("family"), record.get("profile")) != (name, family, profile):
                    raise ValueError(f"profile manifest identity mismatch: {profile_path}")
                if record.get("delivery_status") == "in-development":
                    raise ValueError(f"Draft profile cannot be marked delivered: {profile_path}")
                if record.get("evidence", {}).get("profile") != profile:
                    raise ValueError(f"Missing or mismatched profile evidence: {profile_path}")
                platform["evidence"].append(record["evidence"])
        operators.append(op)
    actual = {p.parent.name for p in (root / "ops").glob("*/manifest.yaml")
              if yaml.safe_load(p.read_text()).get("delivery_status") != "in-development"}
    if actual != set(names) or len(names) != len(set(names)):
        raise ValueError("operator manifest inventory differs from operator_order")
    meta["operators"] = operators
    return meta


def approvals(root):
    path = root / "configs/release/approved.json"
    if not path.exists():
        return set()
    if __package__:
        from .release_manifest import approved_entries
    else:
        from release_manifest import approved_entries
    return approved_entries(root)


def candidate_sources(root, catalog):
    """Render source links even in a partial development checkout.

    Full coverage and runtime file checks are enforced by the wheel build.
    """
    spec = root / "configs/release/candidates.yaml"
    if not spec.exists():
        return {}
    available = {(op["name"], p) for op in catalog["operators"]
                 for platform in op["platforms"].values() for p in platform["profiles"]}
    mapped = {}
    for target, fields in yaml.safe_load(spec.read_text())["profiles"].items():
        for name in fields["operators"]:
            sources = [target] + [p for p, scope in fields.get("evidence", {}).items()
                                  if name in scope["operators"]]
            refs = [(name, p) for p in sources if (name, p) in available]
            for i, ref in enumerate(refs):
                mapped[ref] = target, i == 0
    return mapped


def release_state(name, profile, approved, candidates):
    key = (name, profile)
    target, primary = candidates.get(key, (profile, True)) if isinstance(candidates, dict) else (profile, True)
    if not primary:
        return f"安装候选 {target} 的补充证据"
    if (name, target) in approved:
        return "已批准随包发布"
    if key in candidates:
        if target != profile:
            return f"候选实测环境 {target}，尚未批准"
        return "候选实测，尚未批准"
    return "未列入候选包"


def link(path, source, label):
    return f"[{label}]({os.path.relpath(source, path.parent)})"


def record_for(platform, profile):
    records = platform.get("evidence", [])
    if isinstance(records, dict):
        records = [records]
    matches = [r for r in records if r.get("profile", profile) == profile]
    if len(matches) != 1:
        raise ValueError(f"profile needs exactly one evidence record: {profile}")
    return matches[0]


@lru_cache(maxsize=512)
def _read_yaml(path, modified_ns):
    return yaml.safe_load(path.read_text())


def profile_manifest(root, op, family, profile):
    path = root / "ops" / op["directory"] / "reports" / family / profile / "manifest.yaml"
    data = _read_yaml(path, path.stat().st_mtime_ns)
    summaries = data.get("summary", {})
    if not isinstance(summaries, dict):
        raise ValueError(f"summary must be a mapping: {path}")
    for key in summaries:
        if key not in SUMMARY:
            raise ValueError(f"unknown summary item {key}: {path}")
    summaries = dict(summaries)
    if data.get("implementation_source"):
        summaries["environment"] = {"value": data["implementation"],
                                    "source": data["implementation_source"]}
    for key, summary in summaries.items():
        if not isinstance(summary, dict) or not summary.get("value"):
            raise ValueError(f"summary needs value: {path}:{key}")
        source = summary.get("source")
        if not source and summary.get("value") not in ("未登记", "未执行", "待填写", "待核实"):
            raise ValueError(f"summary needs a traceable source: {path}:{key}")
        if source:
            if not isinstance(source, dict) or source.get("profile") != profile:
                raise ValueError(f"summary source must explicitly belong to {profile}: {path}:{key}")
            relative = source.get("path", "").split("#", 1)[0]
            target = (root / relative).resolve()
            if Path(relative).is_absolute() or not target.is_relative_to(root.resolve()) or not target.is_file():
                raise ValueError(f"summary source does not exist inside repository: {path}:{key}")
            if target.name == "manifest.yaml":
                raise ValueError(f"summary source cannot refer to a manifest: {path}:{key}")
            parts = target.relative_to(root.resolve()).parts
            if (len(parts) >= 6 and parts[0] == "ops" and parts[2] == "reports"
                    and parts[3] in dict(FAMILIES) and parts[3:5] != (family, profile)):
                raise ValueError(f"summary points to a different profile: {path}:{key}")
    return data


def source_link(root, page, source):
    path, _, anchor = source["path"].partition("#")
    target = root / path
    if not anchor and target.parent in (page.parents[2], page.parents[3]) and path.endswith(".md"):
        if target.name in ("README.md", "PLATFORM.md", "MERGE.md", "REPORT.md",
                           "test-report.md", "accuracy.md", "performance.md", "development.md"):
            anchor = "original-report"
    ref = os.path.relpath(target, page.parent) + ("#" + anchor if anchor else "")
    locator = f"，定位 {source['locator']}" if source.get("locator") else ""
    return f"[来源]({ref}){locator}"


def summary_value(data, item):
    value = data.get("summary", {}).get(item, {}).get("value")
    if value:
        return value
    if item == "level":
        return data["evidence"]["level"]
    if item == "e2e":
        return data["evidence"].get("basis") or "未登记消费者"
    return "暂无独立摘要"


def cell_text(detail):
    """Keep a shortened summary from swallowing the next profile's link."""
    plain = " ".join(str(detail).replace("`", "").replace("**", "").split())
    if len(plain) > 80:
        plain = plain[:77].rstrip() + "…"
    return escape(plain, quote=False).translate(str.maketrans({
        "[": "&#91;", "]": "&#93;", "|": "&#124;", "\\": "&#92;",
    }))


def table(root, op, page, approved, section=None, candidates=()):
    lines = ["| 验收项目 | " + " | ".join(label for _, label in FAMILIES) + " |", "|" + "---|" * 7]
    for item, label, destination in ITEMS:
        if section and destination not in (section, "README", "e2e"):
            continue
        cells = []
        for family, _ in FAMILIES:
            platform = op["platforms"].get(family)
            if not platform:
                cells.append("—")
                continue
            entries = []
            for profile in platform["profiles"]:
                record = record_for(platform, profile)
                data = profile_manifest(root, op, family, profile)
                target = root / "ops" / op["directory"] / "reports" / family / profile
                target /= f"{destination}.md"
                if item == "review":
                    detail = record.get("status") or "未声明"
                elif item == "release":
                    detail = release_state(op["name"], profile, approved, candidates)
                elif item == "environment":
                    detail = data.get("implementation") or "未登记实现方式"
                else:
                    detail = summary_value(data, item)
                detail = cell_text(detail)
                entries.append(link(page, target, profile) + ("<br>" + detail if detail else ""))
            cells.append("<br><br>".join(entries))
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generated_block(root, op, page, approved, section=None, candidates=()):
    intro = ""
    if page.name == "README.md" and page.parent.name == op["directory"]:
        intro = ("## 公共契约与使用入口\n\n" + op["purpose"] + "\n\n"
                 "数学与输入语义见 " + link(page, page.parent / "reference.py", "独立参考实现")
                 + "，调用示例见 " + link(page, page.parent / "example.py", "example.py")
                 + "，注入接口见 " + link(page, page.parent / "register.py", "register.py") + "。\n\n"
                 "输入 dtype、shape、布局、前反向及回退支持按下表各 profile 分别说明。"
                 "开发验证可在仓库根目录运行 `python3 ops/" + op["directory"] + "/example.py <profile>`，"
                 "发布包的安装与启用方式见 " + link(page, root / "docs/installation.md", "安装说明") + "。\n\n")
    return (f"{BEGIN}\n" + intro + "## 当前平台交付导航\n\n"
            "本表由算子 manifest 生成。证据等级、审阅状态与随包发布资格分别列出，"
            "未登记平台保留扩展位置。硬件型号以对应 profile 的环境锁为准。\n\n"
            + table(root, op, page, approved, section, candidates)
            + "\n\n" + " · ".join(link(page, root / "ops" / op["directory"] / "reports" / f"{key}.md",
                                     label + "对照") for key, label in SECTIONS.items())
            + "\n\n点击环境名查阅对应分册。历史实验保留原适用范围，安装资格与审阅状态分别核对。\n"
            + '\n<a id="original-report"></a>\n' + END + "\n")


def historical_content(original):
    """Demote Markdown headings, keeping comments and examples byte-for-byte."""
    fence = None
    result = []
    for line in original.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token.startswith(fence) and not line[marker.end():].strip():
                fence = None
        elif fence is None:
            line = re.sub(r"^(#{1,5}) ", r"#\1 ", line)
        result.append(line)
    return "".join(result)


def with_block(original, block):
    if BEGIN in original:
        start = original.index(BEGIN)
        end = original.index(END, start) + len(END)
        return original[:start] + block.rstrip("\n") + original[end:]
    title = re.search(r"^# (.+)$", original, re.M)
    title = title.group(1) if title else "算子交付资料"
    return ("# " + title + "\n\n" + block + '\n<details>\n'
            "<summary>历史开发与验证记录（原有日期和平台范围）</summary>\n\n"
            + historical_content(original) + "\n</details>\n")


def profile_outputs(root, op, family, platform, profile, approved, candidates=()):
    base = root / "ops" / op["directory"]
    folder = base / "reports" / family / profile
    rec = record_for(platform, profile)
    data = profile_manifest(root, op, family, profile)
    result = {}
    page = folder / "README.md"
    device = root / "configs/devices" / f"{profile}.yaml"
    env = root / "configs/env" / f"{profile}.lock.yaml"
    state = release_state(op["name"], profile, approved, candidates)
    implementation = (data.get("implementation") or "未登记实现方式").rstrip().rstrip("。")
    scope = (rec.get("basis") or "未登记消费者证据，不能推断覆盖范围").rstrip().rstrip("。")
    text = (f"{op['purpose']}\n\n"
            f"- 实现路径为 {implementation}。\n"
            f"- 证据等级为 **{rec['level']}**，审阅状态为 **{rec.get('status') or '未声明'}**。\n"
            f"- 发布状态为 **{state}**。\n"
            f"- 已验证范围为 {scope}。\n\n")
    if rec.get("review_url"):
        text += f"[源码验收记录]({rec['review_url']})仅适用于上述实验范围。安装验收单独记录。\n\n"
    text += "环境入口为 " + link(page, device, "设备 profile")
    if env.exists():
        text += "、" + link(page, env, "环境锁")
    text += "。\n\n"
    if data.get("implementation_source"):
        text += "实现依据为 " + source_link(root, page, data["implementation_source"]) + "。\n\n"
    text += " | ".join(link(page, folder / f"{key}.md", label) for key, label in SECTIONS.items()) + "\n\n"
    text += "公共契约和使用方式见 " + link(page, base / "README.md", "算子说明") + "。\n"
    text += "\n本 profile 的维护入口为 " + link(page, folder / "manifest.yaml", "manifest.yaml") + "，填写带来源的 summary 后重新生成导航，正文可独立维护。\n"
    result[page] = profile_page(page, f"{op['name']} · {profile}", text)
    for key, label in SECTIONS.items():
        page = folder / f"{key}.md"
        lines = [f"适用范围为 `{profile}`，实现方式为 {implementation}。", "",
                 f"证据等级 **{rec['level']}**，审阅状态 **{rec.get('status') or '未声明'}**。", ""]
        for item, item_label, destination in ITEMS:
            if destination != key:
                continue
            value = summary_value(data, item)
            source = data.get("summary", {}).get(item, {}).get("source")
            if source:
                value += "（" + source_link(root, page, source) + "）"
            lines += [f"- **{item_label}** {value}"]
        if key == "e2e":
            lines += ["", "C0 为契约与直调，C1 为最小消费者，C2 为实际引擎消费，routing-boundary 为路由边界证据。仅按本 profile 的既有证据解释，不增加完整训练或双卡要求。"]
        refs = [rec["report"]] if rec.get("report") and key == "e2e" else []
        if refs:
            lines += ["", "本 profile 显式登记的消费者证据如下，共享报告仅取该环境记录。", ""]
            lines += ["- " + link(page, root / ref, ref) for ref in refs]
        archive = base / "REPORT.md" if key == "e2e" else base / "reports" / f"{key}.md"
        original = archive.read_text()
        if BEGIN not in original or "<summary>历史开发与验证记录" in original:
            lines += ["", f"[返回环境首页](README.md) · [查阅历史{label}材料]({os.path.relpath(archive, page.parent)}#original-report)",
                      "", "历史材料可能涉及多套环境，请展开原始记录，按本页环境名核对。未单列的项目不推定为通过。", ""]
        else:
            public = os.path.relpath(base / "reports" / f"{key}.md", page.parent)
            lines += ["", f"[返回环境首页](README.md) · [查看跨平台{label}对照]({public})", ""]
        result[page] = profile_page(page, f"{op['name']} · {profile} · {label}", "\n".join(lines))
    return result


def profile_page(page, title, content):
    """Update only a marked block, preserving independently written report text."""
    begin, end = "<!-- profile-report:begin -->", "<!-- profile-report:end -->"
    block = begin + "\n" + content.rstrip() + "\n" + end
    raw = page.read_text() if page.exists() else ""
    if begin in raw:
        start, stop = raw.index(begin), raw.index(end) + len(end)
        return raw[:start] + block + raw[stop:]
    if not raw:
        return "# " + title + "\n\n" + block + "\n\n## 实验记录与说明\n\n本 profile 暂无新增手写记录，可在此补充复现过程、限制与原始数据说明。\n"
    first, _, rest = raw.partition("\n")
    return first + "\n\n" + block + "\n" + rest


def outputs(root=ROOT):
    catalog = aggregate(root)
    approved = approvals(root)
    candidates = candidate_sources(root, catalog)
    result = {root / "ops/catalog.yaml": "# Generated from configs/operator_catalog.yaml and ops/*/manifest.yaml.\n" + yaml.safe_dump(catalog, allow_unicode=True, sort_keys=False)}
    for op in catalog["operators"]:
        base = root / "ops" / op["directory"]
        public = [(base / name, None) for name in ("README.md", "REPORT.md", "PLATFORM.md", "MERGE.md")]
        public += [(base / "reports" / f"{section}.md", section) for section in SECTIONS]
        for path, section in public:
            block = generated_block(root, op, path, approved, section, candidates)
            if path.exists():
                rendered = with_block(path.read_text(), block)
            elif section == "e2e":
                rendered = ("# 端到端\n\n" + block + "\n## 消费者与证据范围\n\n"
                            "按上表的环境链接查阅消费者、命中阶段、基线与注入结果。"
                            "最小消费者只证明对应计算链，真实引擎以实际阶段的命中记录为准。\n")
            else:
                raise ValueError(f"Missing public operator document: {path}")
            title = f"{op['name']} · " + (SECTIONS[section] if section else {"README.md": "算子使用与交付", "REPORT.md": "交付总结", "PLATFORM.md": "平台绑定", "MERGE.md": "多平台合入"}[path.name])
            result[path] = re.sub(r"^# .+$", "# " + title, rendered, count=1, flags=re.M)
        for family, platform in op["platforms"].items():
            for profile in platform["profiles"]:
                result.update(profile_outputs(root, op, family, platform, profile, approved, candidates))
    template = root / "templates/operator"
    template_pages = [template / name for name in ("README.md", "OPERATOR.md", "REPORT.md", "PLATFORM.md", "MERGE.md")]
    template_pages += [template / "reports" / f"{section}.md" for section in SECTIONS]
    for page in template_pages:
        if not page.exists():
            continue
        intro = (f"{BEGIN}\n## 六平台交付范围\n\n"
                 "每个已实现 profile 独立登记证据，硬件与运行时以设备 profile 为准。"
                 "公共契约与平台实验分别维护。\n\n"
                 "| 验收项目 | " + " | ".join(label for _, label in FAMILIES) + " |\n"
                 + "|" + "---|" * 7 + "\n"
                 + "\n".join("| " + label + " | " + " | ".join("待开发" for _ in FAMILIES) + " |"
                             for _, label, destination in ITEMS
                             if page.parent == template or destination in (page.stem, "README", "e2e")) + "\n\n"
                 + "资料组织见 " + link(page, template / "reports/_platform/README.md", "平台交付模板")
                 + "。未填实验结果不代表通过，随包发布另需安装验收。\n"
                 + END + "\n")
        raw = page.read_text()
        if BEGIN in raw:
            start, stop = raw.index(BEGIN), raw.index(END) + len(END)
            result[page] = (raw[:start] + intro.rstrip() + raw[stop:]).rstrip() + "\n"
        else:
            first, _, body = raw.partition("\n")
            result[page] = (first + "\n\n" + intro + "\n" + body).rstrip() + "\n"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = []
    for path, content in outputs().items():
        if path.exists() and path.read_text() == content:
            continue
        stale.append(str(path.relative_to(ROOT)))
        if not args.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    if args.check and stale:
        print("Operator reports are stale:\n" + "\n".join(stale))
        return 1
    print(f"Operator reports {'checked' if args.check else 'generated'}; {len(stale)} changed files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
