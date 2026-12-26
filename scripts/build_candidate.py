#!/usr/bin/env python3
"""Generate the release inventory and assemble a reproducible offline test kit."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

if __package__:
    from .check_qualification import read_wheel
    from .delivery_matrix import FAMILIES, LABELS, matrix_rows, render_matrix
    from .operator_reports import aggregate, profile_manifest
    from .release_manifest import ROOT, approved_entries, candidate_manifest, manifest_json
else:
    from check_qualification import read_wheel
    from delivery_matrix import FAMILIES, LABELS, matrix_rows, render_matrix
    from operator_reports import aggregate, profile_manifest
    from release_manifest import ROOT, approved_entries, candidate_manifest, manifest_json


def release_notes(manifest, root=ROOT, offline=False):
    version = manifest["version"]
    entries = manifest["entries"]
    operators = {e["operator"]: e for e in entries}
    profiles = manifest["profiles"]
    labels = dict(zip(FAMILIES, LABELS))
    approved = approved_entries(root)
    matrix = "MATRIX.md" if offline else "../ops/README.md"
    wheel = f"flagos_op-{version}-py3-none-any.whl"
    lines = [
        f"# FlagOS-OP {version} 候选包", "",
        "本包为 GitHub 预发布候选，仅供平台安装自测。实机验收和稳定版发布分别确认。",
        f"[六平台开发总表]({matrix})记录源码覆盖。本轮安装候选含 **{len(operators)} 个算子、"
        f"{len(profiles)} 套环境、{len(entries)} 个组合**，其中 {len(approved)} 个已获安装验收批准。", "",
        "## 平台自测清单", "",
        "每个环境运行一次未注入基线，每个算子分别验证 only、all、context 和 spawn。"
        "用例数是成功报告必须包含的记录数。点击算子名可查看来源环境的证据。", "",
        "| 平台 | 安装环境 | PyTorch | FlagGems | 用例数 | 待测算子 |",
        "|---|---|---|---|---:|---|",
    ]
    included = set()
    for p in profiles:
        family, name = p["vendor_names"][0], p["name"]
        included.add(family)
        profile = f"`{name}`" if offline else f"[`{name}`](../configs/env/{name}.lock.yaml)"
        names = []
        for entry in entries:
            if entry["profile"] == name:
                op = entry["operator"]
                source = entry["source_records"][0]["profile"]
                link = (f"MATRIX.md#profile-{op}-{source}" if offline else
                        f"../ops/{op}/reports/{family}/{source}/README.md")
                names.append(f"[{op}]({link})")
        lines.append(f"| {labels[family]} | {profile} | `{p['torch']}` | `{p['flag_gems']}` | "
                     + f"{1 + 4 * len(names)} | " + "、".join(names) + " |")
    other = [label for family, label in labels.items() if family not in included]
    if other:
        lines += ["", "、".join(other) + " 保留在总表，本次没有可注入的候选实现。"]
    exclusions = manifest["exclusions"]
    source_count = sum(len(e["source_records"]) for e in entries)
    lines += ["", "## 昆仑芯 P800 双环境", "",
              "请在 [#88](https://github.com/FLAG-OP/FlagOS-OP/issues/88) 分开回传两套环境的结果。"
              "5.0 增加六个稠密入口。GELU 仅注册 AutogradCUDA，使用默认 native 路由，"
              "请先取消 GELU_P800_IMPL。底层委托保留的原生入口见 status() 中的 native_preserved。"
              "4.2 保留原有范围。软件栈不匹配时请记录阻塞。", "",
              "若 XMLIR 仅报告 GPU，工具会核查 xpu-smi 的同型号 P800 设备清单。"
              "缺少设备信息时不授予安装验收。请在隔离环境中确保厂商扩展与命令可用。", "",
              "## 其他平台已知限制", "",
              "昇腾与真武在 RC2 中报告了全量启用时的 square 反向断链。"
              "昇腾短序列注意力反向可能产生 NaN。"
              "RC3 保留原始训练步和梯度检查。这些问题仍需框架侧修复和实机复验。", "",
              "真武 810E 上另有一处运行时补齐，不在清单里，也不计入安装组合（issue #87）。"
              "FlagGems 只把非原地 `aten::square` 登记到设备键，ATen 为它声明的 "
              "CompositeImplicitAutograd 分解被取代，全量启用下 `x.square()` 的输入梯度丢失。"
              "FlagGems 注册该入口时，运行时换成可求导的实现：前向仍是 FlagGems 的 kernel，"
              "反向为 `2x`，同时登记设备键和 Autograd 键。布尔 `index_add`/`index_add_` 会下沉到 "
              "PPU Triton 不支持的 int1 原子操作，运行时把 bool 输入分流到 int32 域的 OR 语义实现，"
              "非 bool 输入原样透传。FlagGems 的 `embedding_backward` kernel 在 autograd 引擎反向"
              "场景会返回未初始化内存，运行时把该入口移出注册集，保留原生分解路径。三项调整只对 "
              "`thead-ppu-c2` 生效，尊重 include/exclude 与 cpp_patched，`only`、`context` 与 "
              "`spawn` 行为不变，可在 `status()` 的 `autograd_companions` 与 `native_fallbacks` "
              "里核对。`square_` 与 `square.out` 保持 FlagGems 原样。", "",
              "## 源码与安装范围", "",
              f"共核对 {source_count + len(exclusions)} 条源码环境记录。"
              f"{source_count} 条映射到安装候选，{len(exclusions)} 条暂不注入。"
              "同一平台有多套环境时，下表按算子去重。", "",
              "| 平台 | 主线登记 | 安装候选 | 仅源码 |", "|---|---:|---:|---:|"]
    for family, label in labels.items():
        stacks = {p["name"] for p in profiles if p["vendor_names"] == [family]}
        selected = {e["operator"] for e in entries if e["profile"] in stacks}
        source_only = {e["operator"] for e in exclusions if e["family"] == family} - selected
        lines.append(f"| {label} | {len(selected | source_only)} | {len(selected)} | {len(source_only)} |")
    lines += ["", "### 跨环境复测", ""]
    for e in entries:
        for ref in e["source_records"]:
            if not ref.get("reason"):
                continue
            note = f"- `{ref['profile']}` → `{e['profile']}`。{ref['reason']}"
            if note not in lines:
                lines.append(note)
    lines += ["", "### 仅保留源码回归的项目", "",
              "| 算子 | 来源环境 | 暂不注入的原因 |", "|---|---|---|"]
    for op, reason in dict.fromkeys((e["operator"], e["reason"]) for e in exclusions):
        names = [f"`{e['profile']}`" for e in exclusions if e["operator"] == op and e["reason"] == reason]
        lines.append(f"| `{op}` | {'、'.join(names)} | {reason} |")
    lines += [
        "", "只有厂商、设备类型、型号以及框架版本都匹配时才接入。"
        "同一硬件上的不同环境分别回传。请在已有厂商驱动和匹配运行时的 Python 3.10+ 隔离环境中执行。"
        "设备型号以环境锁和实际探测输出为准，昇腾开发栈登记的设备名为 `910_9382`。", "",
        "平头哥 sdpa_math 沿用历史引擎验证的 `torch_level` 实现，昆仑芯使用 `p800_fast_level`，"
        "昇腾本轮使用 `triton_level`，需重新验证。寒武纪 embedding 的历史报告基于 "
        "PyTorch 2.11.0+cpu 和 FlagGems 5.3.5，本轮以表中环境锁版本为准，需重新实测。"
        "昆仑芯 SpMM 的部分 Gowalla 原件与文字报告所列环境名不一致，安装验证仅采信本轮匹配环境的回传。", "",
        "清单中 paired 入口同时登记设备键和 Autograd 键，单独取证 inference_mode 命中。"
        "autograd 入口只登记 Autograd 键，inference_mode 下保留原有设备路径。"
        "基础算子采用 PyTorch 组合实现，不能沿用历史 Triton 性能结论。"
        "已验收的引擎路由边界需另有直调证据才可测试安装。直调成功不能证明真实模型消费。", "",
        "只有 `enable(unused=...)` 的 FlagGems 4.2 环境会获得显式列表形式的 "
        "`only_enable(include=[...])` 与 `use_gems(include=[...])` 兼容入口，"
        "该环境不支持通过兼容入口加载默认配置或 YAML 文件。", "",
        # docs/release.md 由本函数生成后提交。说明文字改在这里再重新生成，
        # 直接改页面会让 build_candidate.py --check 失败（issue #86）。
        "昇腾 910C 上另有一处运行时补齐，不在清单里，也不计入安装组合。"
        "FlagGems 只把非原地 `aten::square` 登记到设备键，ATen 为它声明的 CompositeImplicitAutograd 分解被取代，全量启用下 `x.square()` 的输入梯度丢失；spmm 与 sdpa_math 消费者的 `square()` 损失因此得到全零或缺项的梯度（issue #86）。"
        "FlagGems 注册该入口时，运行时换成可求导的实现：前向仍是 FlagGems 的 kernel，反向为 `2x`，同时登记设备键和 Autograd 键。"
        "`only`、`context` 与 `spawn` 不注册 `square`，行为不变。"
        "`square_` 与 `square.out` 保持 FlagGems 原样，二者与 ATen 的差异见 #94。",
        "", "## 安装和回传", "",
        "解压后进入含 wheel 的目录。安装不下载依赖。若已安装同版旧包，先卸载该包或在安装命令中加入 `--force-reinstall`。", "",
        "```bash", "sha256sum -c SHA256SUMS",
        f"python3 -m pip install --no-index --no-deps ./{wheel}",
        f"python3 verify_installed.py --wheel ./{wheel} --output result.json", "```", "",
        "脚本在隔离进程中自动识别当前环境。可加 `--profile <环境名>` 核对预期环境，用 `--device 0` 选择可见卡序号。"
        "仅通过 PYTHONPATH 或用户 site 安装的依赖在隔离模式下不可用。"
        "同一进程请使用同型号设备，启动前设置厂商可见卡环境变量。", "",
        "无论成功还是失败，请按环境名命名并回传原始 JSON。报告包含安装路径、版本、硬件、测试输出、耗时和错误日志，"
        "回传前请检查日志中是否有环境敏感信息。失败时同时说明复现命令。无需上传权重或训练数据。", "",
        "## 业务调用", "",
        "安装后重启进程。原有的 `flag_gems.enable()`、`only_enable(include=[...])` 和 `use_gems()` "
        "通过同一注册器使用候选实现。仅安装或导入 Python 不会主动调用 enable。"
        "下例适用于包含 embedding 的环境。mlu590 环境请使用 scaled_dot_product_attention。", "",
        "```python", "import torch", "import flag_gems", "",
        "device = flag_gems.runtime.device.name",
        "weight = torch.arange(32, device=device, dtype=torch.float32).reshape(8, 4)",
        "ids = torch.tensor([1, 4], device=device)",
        'with flag_gems.use_gems(include=["embedding"]):',
        "    result = torch.nn.functional.embedding(ids, weight)",
        "    import flagos_op", '    print(result, flagos_op.status()["operators"])', "```", "",
        "诊断中的 `offered` 仅表示实现交给注册器，`consumed` 且 `hits > 0` 记录实际成功调用。"
        "退出上下文后状态为 `context_exited`。遇到不匹配环境请查看 `flagos_op.status()` 的 "
        "`hardware`、`versions`、`reason`。新进程可用 `FLAGOS_OP_DISABLE=1 python3 app.py` 临时禁用，"
        "用 `python3 -m pip uninstall flagos-op` 卸载后重启。避免叠加同一入口的源码手工注册。", "",
        "## 算子范围", "", "| 算子 | ATen 入口 | 本次范围 |", "|---|---|---|",
    ]
    variants = {(e["operator"], e["schema"]): e for e in entries}
    for (op, schema), e in variants.items():
        if sum(key[0] == op for key in variants) > 1:
            stacks = [entry["profile"] for entry in entries if (entry["operator"], entry["schema"]) == (op, schema)]
            op += " / " + "、".join(stacks)
        lines.append(f"| `{op}` | `aten::{e['schema']}` | {e['scope']} |")
    lines += [
        "", "wheel 只包含启动钩子、注册适配、运行时清单和指定实现及其依赖。"
        "开发示例、基准、黄金数据、厂商框架和完整引擎均不随 wheel 安装。"
        "C0、待审阅记录及缺少兼容适配的实现保留在源码层。", "",
        "## 回收与验收", "",
        "在离线包目录将各环境的 JSON 放入 `reports/` 后执行。此步骤只需要 Python 标准库。", "",
        "```bash", f"python3 check_qualification.py --wheel ./{wheel} reports/*.json", "```", "",
        "工具检查 wheel 摘要、已安装文件、环境、原生基线、逐项启用、全量启用、上下文退出和 spawn 子进程。"
        "比较固定输入、输出形状、dtype、数值及下游 loss，浮点容差为 `atol=rtol=5e-4`。"
        "embedding 验证 padding 和重复索引的权重梯度。因部分设备缺少原生频率缩放反向，"
        "该项基线保留设备前向并使用预先计算的 CPU 参考梯度，基线耗时不能用于训练加速比。"
        "SDPA 与六返回值 attention 使用独立 CPU 数学参考，dropout=0 时只检查 Philox 元数据。"
        "sdpa_math 同时对拍双输出与 Q、K、V 梯度，"
        "SpMM 用稠密对照校验 CSR 前向和两侧梯度。每次预热后同步采样 5 次，耗时用于诊断，不据此宣称加速。"
        "缺少环境、重复报告、零命中或输出不符都会返回非零。", "",
        "通过表示该 wheel 的最小消费者自测通过。真实引擎 C2、源码合入与安装验收分别记录。"
        "审阅人仍需核对设备、命中、回退与实验边界，工具不会自动发布。",
    ]
    if not offline:
        # Repository-only note (P800 CSR companion, issue #88). The offline README inside
        # qualification.zip is generated from the same function and stays unchanged.
        lines += ["", "P800 的 CSR SpMM 另有一处运行时补齐，不在清单里，也不计入安装组合。XMLIR `1.0.0.1` 的 `aten::sparse_mask` 需要未实现的 bool `index_add_`，`torch.sparse_csr_tensor(crow, col, values)` 的 `values` 叶子因此无法求梯度，候选的 CSR SpMM 反向在把 CSR 梯度交回该叶子时失败（issue #88）。注册该环境的 `spmm` 入口时，运行时按 XMLIR 版本门控并探测确认后，替换 CSR 与 CSC 构造的 AutogradCUDA 核：前向仍是厂商 kernel，反向只保留落在自身稀疏模式上的梯度项，不经过 `sparse_mask`。它是对厂商缺口的绕行；`FLAGOS_OP_DISABLE=1` 与卸载后保持原生行为。"]
        lines += ["", "## 源码回归", "",
                  "在未安装候选包的源码环境执行。先按平台导出计划，再切到对应的原环境分别实跑。"
                  "回传原始 JSON 和同目录日志。已登记的源码证据、厂商原生支持、安装候选各自取证。", "",
                  "```bash", "python3 scripts/check_platform_source.py --family ascend --output ascend-plan.json",
                  "python3 scripts/check_platform_source.py --family ascend --profile ascend910 --device 0 --run --output ascend-source.json",
                  "python3 scripts/check_upstream_support.py --plan-only --output upstream-plan.json",
                  "python3 scripts/check_upstream_support.py --platform ascend --device npu:0 --output upstream-ascend.json",
                  "```", "",
                  "源码脚本分别执行 kernel、op 和 framework 入口，保留 C0 语义检查和缺少命中证据的结果。"
                  "上游清单覆盖原台账稠密与稀疏两组的 67 个 P0/P1 项。实际只对 t、split 与三个关联注意力入口"
                  "进行原生和启用 FlagGems 后的小输入复核。平头哥与昆仑芯分别用 thead、kunlunxin 和 cuda:0。"
                  "单项失败保留原始错误。上游探针结果不决定自研包安装是否通过。", "",
                  "## 维护者构建", "",
                  "在源码根目录的独立构建环境安装 build、hatchling、PyYAML 和 CPU PyTorch。"
                  "安装回归使用临时虚拟环境和模拟的 FlagGems 身份，不能替代平台实测。", "",
                  "```bash", "python3 scripts/build_ops_index.py --check",
                  "python3 scripts/evidence_check.py", "python3 scripts/build_candidate.py --check",
                  "python3 -m build --wheel --no-isolation",
                  f"python3 scripts/check_wheel_install.py dist/{wheel}",
                  f"python3 scripts/build_candidate.py --wheel dist/{wheel}", "```", "",
                  "更新[候选配置](../configs/release/candidates.yaml)后运行 `python3 scripts/build_candidate.py` "
                  "刷新本页。构建产物位于 `dist/`。审批格式与变更规则见[维护说明](../configs/release/README.md)。"]
    return "\n".join(lines) + "\n"


def offline_matrix(root=ROOT):
    catalog = aggregate(root)
    by_name = {o["name"]: o for o in catalog["operators"]}
    text = render_matrix(catalog)
    records = ["", "## 主线交付证据摘要", "",
               "下列记录来自源码仓库的环境 manifest。完整原件按各环境标明的路径在仓库中查阅。", ""]
    seen = set()
    for row in matrix_rows(catalog):
        op = row["directory"]
        if op not in by_name:
            continue
        text = text.replace(f"]({op}/README.md)", f"](#op-{op})")
        if op in seen:
            continue
        seen.add(op)
        records += [f'<a id="op-{op}"></a>', "", f"### {op}", "", by_name[op]["purpose"], ""]
        for family, cell in row["cells"].items():
            if cell["status"] != "已开发":
                continue
            for ref in cell["links"]:
                profile = ref["label"]
                anchor = f"profile-{op}-{profile}"
                text = text.replace(f"]({ref['url']})", f"](#{anchor})")
                data = profile_manifest(root, by_name[op], family, profile)
                rec = data["evidence"]
                records += [f'<a id="{anchor}"></a>', "", f"#### {op} · {profile}", "",
                            f"{data.get('implementation') or '未登记实现方式'}。"
                            f"证据等级 {rec['level']}，审阅状态 {rec.get('status') or '未声明'}。", "",
                            rec.get("basis") or "本环境未登记消费者范围。", "",
                            "仓库路径 `ops/" + ref["url"].replace("/README.md", "/manifest.yaml") + "`", ""]
    return "# 六平台开发与交付快照\n\n" + text + "\n".join(records)


def bundle(wheel, out, root=ROOT):
    manifest, digest, _ = read_wheel(wheel)
    expected = candidate_manifest(root)
    version = expected["version"]
    if manifest != expected or wheel.name != f"flagos_op-{version}-py3-none-any.whl":
        raise ValueError("Wheel does not match the current candidate sources and version")
    raw = manifest_json(expected).encode()
    with ZipFile(wheel) as archive:
        if archive.read("flagos_op/manifest.json") != raw:
            raise ValueError("Wheel manifest does not match canonical JSON")
    if approved_entries(root):
        import json
        if json.loads((root / "configs/release/approved.json").read_text())["wheel_sha256"] != digest:
            raise ValueError("Approved wheel SHA256 differs, require a new review")
    files = {wheel.name: wheel.read_bytes(), "manifest.json": raw,
             "README.md": release_notes(manifest, root, offline=True).encode(),
             "MATRIX.md": offline_matrix(root).encode(), "LICENSE": (root / "LICENSE").read_bytes()}
    for name in ("verify_installed.py", "check_qualification.py"):
        files[name] = (root / "scripts" / name).read_bytes()
    files["hardware.py"] = (root / "src/flagos_op/hardware.py").read_bytes()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    out.mkdir(parents=True, exist_ok=True)
    destination = out / f"flagos_op-{version}-qualification.zip"
    with ZipFile(destination, "w") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args(argv)
    path = ROOT / "docs/release.md"
    notes = release_notes(candidate_manifest())
    if args.check or args.wheel:
        if not path.is_file() or path.read_text() != notes:
            parser.exit(1, "Run python3 scripts/build_candidate.py to update docs/release.md\n")
    else:
        path.write_text(notes)
    if args.wheel:
        result = bundle(args.wheel, args.out)
        print(f"{hashlib.sha256(result.read_bytes()).hexdigest()}  {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
