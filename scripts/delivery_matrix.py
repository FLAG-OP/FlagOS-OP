"""Render the versioned delivery inventory without importing device runtimes."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("ascend", "thead", "kunlunxin", "cambricon", "biren", "enflame")
LABELS = ("昇腾 910C", "真武 810E", "昆仑芯 P800", "寒武纪 MLU590", "壁仞 166M", "燧原 GCU")
STATUSES = ("已开发", "正在开发", "已有支持", "未开发")


def load_snapshot(name: str) -> dict:
    return json.loads((ROOT / "configs" / "delivery" / name).read_text(encoding="utf-8"))


def matrix_rows(catalog: dict, ledger: dict | None = None,
                upstream: dict | None = None, tasks: dict | None = None) -> list[dict]:
    """Apply delivered > active task > pinned upstream > unknown precedence."""
    ledger = ledger if ledger is not None else load_snapshot("ledger.json")
    upstream = upstream if upstream is not None else load_snapshot("upstream.json")
    tasks = tasks if tasks is not None else load_snapshot("tasks.json")
    operators = {o["name"]: o for o in catalog.get("operators", [])}
    result = []
    for row in ledger["operators"]:
        item = dict(row, cells={})
        op = operators.get(row["directory"])
        for family in FAMILIES:
            platform = (op or {}).get("platforms", {}).get(family, {})
            evidence = platform.get("evidence", [])
            profiles = sorted({e["profile"] for e in evidence})
            if profiles:
                links = [{"label": p, "url": f"{row['directory']}/reports/{family}/{p}/README.md"}
                         for p in profiles]
                cell = {"status": "已开发", "links": links}
            else:
                active = [t for t in tasks["tasks"] if family in t["families"]
                          and row["directory"] in t["operators"]]
                source = upstream["operators"].get(row["operator"])
                if active:
                    primary = min(active, key=lambda t: (t.get("priority", 100), t["number"]))
                    cell = {"status": "正在开发", "links": [{"label": f"#{primary['number']}", "url": primary["url"]}]}
                elif source:
                    cell = {"status": "已有支持", "links": [{"label": "源码", "url": source["implementation_url"]}]}
                else:
                    cell = {"status": "未开发", "links": []}
            item["cells"][family] = cell
        result.append(item)
    return result


def render_matrix(catalog: dict) -> str:
    """Return Markdown intended for ops/README.md, including totals and provenance."""
    ledger, upstream, tasks = (load_snapshot(n) for n in ("ledger.json", "upstream.json", "tasks.json"))
    rows = matrix_rows(catalog, ledger, upstream, tasks)
    lines = ["## 台账交付总表", "", f"按 {ledger['source']['version']} 台账的四组分类与优先级展示 {len(rows)} 个算子、六个平台，共 {len(rows) * len(FAMILIES)} 个单元格。", "",
             "判定顺序为已开发、正在开发、已有支持、未开发。已开发表示当前 catalog 已登记该平台的实现和证据，具体测试等级、审阅状态与输入限制以链接报告为准。已有支持表示固定版本具有准确 ATen 入口注册及导出的通用实现源码，尚不承诺该设备已实测或本包提供注入。未开发表示本轮没有找到上述证据。", "",
             f"上游依据为 [FlagGems {upstream['version']}]({upstream['source_url']})，固定提交 `{upstream['commit']}`。在研快照日期为 {tasks['checked_at']}，已合入的能力始终优先。台账原状态不参与当前状态判定。", "",
             "| 平台 | 已开发 | 正在开发 | 已有支持 | 未开发 | 合计 |", "|---|---:|---:|---:|---:|---:|"]
    for family, label in zip(FAMILIES, LABELS):
        counts = Counter(r["cells"][family]["status"] for r in rows)
        lines.append("| " + " | ".join([label, *(str(counts[s]) for s in STATUSES), str(len(rows))]) + " |")
    groups = list(dict.fromkeys(r["group"] for r in rows))
    lines.extend(["", "| 四组分类 | P0 | P1 | P2 | 合计 | 已开发 | 正在开发 | 已有支持 | 未开发 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for index, group in enumerate(groups, 1):
        selected = [r for r in rows if r["group"] == group]
        counts = Counter(r["priority"] for r in selected)
        progress = Counter(cell["status"] for r in selected for cell in r["cells"].values())
        lines.append("| " + " | ".join([f"[{group}](#delivery-group-{index})", *(str(counts[p]) for p in ("P0", "P1", "P2")), str(len(selected)), *(str(progress[s]) for s in STATUSES)]) + " |")
    lines.extend(["", "分组进展按算子 × 平台单元格统计，每组进展合计为算子数量的六倍。", ""])
    for index, group in enumerate(groups, 1):
        lines.extend(["", f'<a id="delivery-group-{index}"></a>', "", f"### {group}", "", "| 台账编号 | 算子 | 优先级 | " + " | ".join(LABELS) + " |", "|---|---|---|" + "---|" * len(FAMILIES)])
        for row in sorted((r for r in rows if r["group"] == group), key=lambda r: (r["priority"], r["id"])):
            cells = []
            for family in FAMILIES:
                cell = row["cells"][family]
                short = {"ascend910": "910C", "ascend910-c2-vllm": "910C-C2", "thead-ppu": "810E", "thead-ppu-c2": "810E-C2", "p800-kunlunxin": "P800", "p800-kunlunxin-gems5": "P800-Gems5", "mlu590": "MLU590", "cambricon": "MLU"}
                refs = []
                for link in cell["links"]:
                    label = cell["status"]
                    if len(cell["links"]) > 1:
                        label += f"({short.get(link['label'], link['label'])})"
                    refs.append(f"[{label}]({link['url']})")
                cells.append("、".join(refs) if refs else cell["status"])
            name = f"`{row['operator']}`"
            if any(c["status"] == "已开发" for c in row["cells"].values()):
                name = f"[{name}]({row['directory']}/README.md)"
            lines.append("| " + " | ".join([str(row["id"]), name, row["priority"], *cells]) + " |")
    return "\n".join(lines) + "\n"


def render_tasks(catalog: dict) -> str:
    """Render all follow-up work, including work hidden by delivered precedence.

    Links are absolute so the caller may write this page under docs/ or ops/.
    """
    snapshot = load_snapshot("tasks.json")
    operators = {o["name"]: o for o in catalog.get("operators", [])}
    ledger = {r["directory"]: r for r in load_snapshot("ledger.json")["operators"]}
    lines = ["# 算子交付任务跟踪", "", f"快照日期 {snapshot['checked_at']}。总表仅链接主要实现 PR，本页保留辅助 PR、原始任务和已有算子的后续工作。开放状态不代表验收通过。", "", "| 任务 | 类型 | 算子 | 平台 | 当前主线状态 | 作用 |", "|---|---|---|---|---|---|"]
    labels = dict(zip(FAMILIES, LABELS))
    for task in sorted(snapshot["tasks"], key=lambda t: t["number"]):
        for name in task["operators"]:
            op = operators.get(name)
            for family in task["families"]:
                delivered = bool((op or {}).get("platforms", {}).get(family, {}).get("evidence"))
                scope = ledger.get(name)
                display = scope["operator"] if scope else name + "（台账外目录）"
                state = "已有平台交付，跟踪后续修改" if delivered else "待合入或待补证据"
                role = task.get("role", "实现或核验")
                lines.append(f"| [#{task['number']}]({task['url']}) | {task.get('kind', 'PR')} | `{display}` | {labels[family]} | {state} | {role} |")
    lines.extend(["", "公共整理任务 [#50](https://github.com/FLAG-OP/FlagOS-OP/issues/50) 与 [#71](https://github.com/FLAG-OP/FlagOS-OP/pull/71) 不分摊到所有算子。", ""])
    return "\n".join(lines)
