"""Rebuild public delivery snapshots from the supplied ledger and pinned GitHub sources.

Usage: python configs/delivery/refresh_snapshots.py /path/to/ledger.xlsx
Requires openpyxl and authenticated gh. Only selected non-sensitive fields are exported.
"""
import ast
import base64
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import openpyxl

OUT = Path(__file__).resolve().parent
SHA = "6ed2f39071ef85db26b7e64f0652a162f434959c"
BASE = "https://github.com/flagos-ai/FlagGems/blob/" + SHA + "/"
PINNED_TREE = {}


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path], text=True))


def source(path):
    local = os.environ.get("FLAGGEMS_SOURCE_DIR")
    if local and path in PINNED_TREE:
        candidate = Path(local) / path
        if candidate.is_file():
            data = candidate.read_bytes()
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if blob == PINNED_TREE[path]:
                return data.decode()
    return base64.b64decode(api(f"repos/flagos-ai/FlagGems/contents/{path}?ref={SHA}")["content"]).decode()


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    if api("repos/flagos-ai/FlagGems/commits/v5.4.0")["sha"] != SHA:
        raise RuntimeError("FlagGems v5.4.0 tag changed; review the pinned source before refreshing")
    PINNED_TREE.update({item["path"]: item["sha"] for item in api(f"repos/flagos-ai/FlagGems/git/trees/{SHA}?recursive=1")["tree"]})
    path = Path(sys.argv[1])
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    aliases = {"scaled_dot_product_attention": "sdpa", "_scaled_dot_product_attention_math": "sdpa_math",
               "_efficient_attention_forward": "efficient_attention"}
    operators = []
    for line, row in enumerate(workbook["四组归类"].values, 1):
        if not isinstance(row[0], int):
            continue
        name = row[1].split(".", 1)[1]
        operators.append(dict(id=row[0], operator=row[1], group=row[3], priority=row[7],
                              directory=aliases.get(name, name), source_row=line))
    dump("ledger.json", {"schema": 1, "source": {"version": "1124归类", "sheet": "四组归类",
         "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "fields": ["序号", "算子名称", "四组归类", "优先级"]},
         "operators": operators})
    registry_path = "src/flag_gems/__init__.py"
    registry = ast.parse(source(registry_path))
    exports = {}
    for init in (registry_path, "src/flag_gems/ops/__init__.py", "src/flag_gems/fused/__init__.py"):
        for node in ast.parse(source(init)).body:
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("flag_gems."):
                for alias in node.names:
                    if alias.name != "*":
                        exports[alias.asname or alias.name] = ("src/" + node.module.replace(".", "/") + ".py", alias.name, init, node.lineno)
    tree = set(PINNED_TREE)
    definitions = {}
    mappings = {}
    for node in registry.body:
        if not isinstance(node, ast.Assign) or not any(isinstance(t, ast.Name) and t.id == "_FULL_CONFIG" for t in node.targets):
            continue
        for entry in node.value.elts:
            if not isinstance(entry, ast.Tuple) or len(entry.elts) < 2:
                continue
            key, func = entry.elts[:2]
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str) or not isinstance(func, ast.Name):
                continue
            exported = exports.get(func.id)
            if not exported or exported[0] not in tree:
                continue
            if exported[0] not in definitions:
                definitions[exported[0]] = {n.name: n.lineno for n in ast.walk(ast.parse(source(exported[0])))
                                          if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            line = definitions[exported[0]].get(exported[1])
            if line is None:
                continue
            full = "aten." + key.value.split(".", 1)[0]
            mappings.setdefault(full, []).append(dict(schema="aten::" + key.value, function=exported[1],
                implementation_url=BASE + exported[0] + f"#L{line}", registration_url=BASE + registry_path + f"#L{entry.lineno}",
                export_url=BASE + exported[2] + f"#L{exported[3]}"))
    upstream = {}
    for row in operators:
        entries = mappings.get(row["operator"], [])
        if entries:
            upstream[row["operator"]] = dict(implementation_url=entries[0]["implementation_url"], overloads=entries)
    dump("upstream.json", dict(schema=1, version="v5.4.0", commit=SHA, source_url=BASE + registry_path,
         rule="准确 ATen 基名注册 + 显式函数导出 + 固定树中实现文件存在；通用源码用于六平台的已有支持，不代表设备验证或本包注入。未找到不推定不存在。",
         operators=upstream))
    opened = api("repos/FLAG-OP/FlagOS-OP/issues?state=open&per_page=100")
    # Platform scopes reviewed against titles, PR descriptions and changed operator paths.
    scopes = {84: ["kunlunxin"], 82: ["ascend", "thead", "kunlunxin", "cambricon", "biren"],
              79: ["ascend", "thead", "kunlunxin", "cambricon", "biren"], 77: ["kunlunxin"],
              76: ["thead"], 68: ["kunlunxin"], 65: ["kunlunxin"], 64: ["kunlunxin"],
              63: ["ascend"], 62: ["kunlunxin"], 58: ["biren"], 56: ["thead"],
              55: ["thead"], 53: ["cambricon"], 52: ["cambricon"], 49: ["kunlunxin"],
              48: ["kunlunxin"], 40: ["cambricon"], 35: ["kunlunxin"], 34: ["ascend"]}
    issue_ops = {84: ["gelu"], 82: ["matmul"], 79: ["softmax", "layer_norm"], 77: ["gelu"],
                 76: ["_local_scalar_dense", "detach", "detach_", "empty_like", "empty_strided", "item", "result_type", "scatter_"],
                 68: ["linear", "layer_norm", "native_layer_norm", "gelu", "softmax", "_softmax"],
                 63: ["scatter_"], 62: ["scatter_"], 58: ["matmul"], 53: ["matmul"],
                 52: ["sdpa_math"], 49: ["sigmoid"], 48: ["embedding", "sdpa_math"], 35: ["matmul"],
                 34: ["_local_scalar_dense", "clone", "detach", "detach_", "empty_like", "empty_strided", "item", "result_type", "type_as"],
                 65: ["efficient_attention"], 64: ["linear", "layer_norm", "native_layer_norm", "gelu", "softmax", "_softmax"],
                 56: ["efficient_attention"], 55: ["linear", "layer_norm", "native_layer_norm", "gelu", "matmul", "softmax", "_softmax"], 40: ["embedding"]}
    tasks = []
    for issue in opened:
        number = issue["number"]
        if number not in scopes:
            continue
        dirs = issue_ops.get(number)
        files = []
        if "pull_request" in issue:
            files = api(f"repos/FLAG-OP/FlagOS-OP/pulls/{number}/files?per_page=100")
            page = 2
            while len(files) == (page - 1) * 100:
                more = api(f"repos/FLAG-OP/FlagOS-OP/pulls/{number}/files?per_page=100&page={page}")
                files.extend(more)
                if len(more) < 100:
                    break
                page += 1
            if dirs is None:
                dirs = sorted({f["filename"].split("/")[1] for f in files if f["filename"].startswith("ops/") and len(f["filename"].split("/")) > 2})
        priority = {82: 1, 68: 1, 76: 1, 63: 1, 62: 1, 79: 2, 77: 20, 84: 30}.get(number, 10 if "pull_request" in issue else 50)
        role = {82: "matmul 五平台实现整合主 PR", 68: "P800 六入口主实现 PR", 77: "GELU 历史实现与证据，迁移至 #68", 84: "GELU 证据迁移辅助 PR", 35: "P800 matmul 原始 PR，由 #82 整合", 53: "MLU matmul 原始 PR，由 #82 整合", 58: "壁仞 matmul 原始 PR，由 #82 整合"}.get(number, "平台实现或核验" if "pull_request" in issue else "需求与验收跟踪")
        tasks.append(dict(number=number, url=issue["html_url"], title=issue["title"],
                          kind="PR" if "pull_request" in issue else "Issue", priority=priority, role=role,
                          updated_at=issue["updated_at"], families=scopes[number], operators=dirs,
                          scope_basis="题目及正文平台与算子范围人工核对；完整 PR 修改路径留存用于复核，不将继承分支中的其他目录推定为本任务范围",
                          inspected_file_count=len(files),
                          files_source=f"https://api.github.com/repos/FLAG-OP/FlagOS-OP/pulls/{number}/files?per_page=100" if files else None))
    dump("tasks.json", dict(schema=1, checked_at=datetime.now(timezone.utc).date().isoformat(),
         source_url="https://api.github.com/repos/FLAG-OP/FlagOS-OP/issues?state=open&per_page=100",
         scope_review="Platform scopes reviewed 2026-12-15; refresh requires reviewing scopes for newly opened work.",
         excluded_management_only=[50, 71], tasks=tasks))
    print(f"ledger={len(operators)} upstream={len(upstream)} active_tasks={len(tasks)}")


if __name__ == "__main__":
    main()
