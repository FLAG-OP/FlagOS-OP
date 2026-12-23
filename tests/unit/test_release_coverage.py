"""Reconcile every operator environment with the actual candidate allowlist."""
from collections import Counter
from copy import deepcopy

import pytest

from scripts import release_manifest as release
from scripts import check_qualification as qualification
from scripts.verify_installed import SUPPORTED


@pytest.fixture(scope="module")
def catalog():
    return release._sources(release.ROOT)


def test_every_source_is_accounted_for_once(catalog):
    manifest = release.candidate_manifest()
    selected = [(ref["profile"], e["operator"]) for e in manifest["entries"]
                for ref in e["source_records"]]
    excluded = [(e["profile"], e["operator"]) for e in manifest["exclusions"]]
    assert Counter(selected + excluded) == Counter(catalog.keys())
    assert {e["operator"] for e in manifest["entries"]} == SUPPORTED
    assert all(e["reason"] for e in manifest["exclusions"])
    assert not (set(selected) & set(excluded))
    assert all(e["level"] != "C0" for _, e in (catalog[key] for key in selected))


@pytest.mark.parametrize("problem", ("missing", "duplicate", "wrong-family", "empty-reason",
                                      "no-direct-proof", "pending-review", "wrong-probe"))
def test_bad_source_mapping_fails_build(problem, catalog, monkeypatch):
    records = deepcopy(catalog)
    spec = release._read(release.ROOT / "configs/release/candidates.yaml")
    monkeypatch.setattr(release, "_sources", lambda root: records)
    stack = spec["profiles"]["ascend910"]
    overlap = stack["evidence"]["ascend910-c2-vllm"]
    if problem == "missing":
        del stack["operators"]["sdpa"]
    elif problem == "duplicate":
        overlap["operators"].append("linear")
    elif problem == "wrong-family":
        stack["evidence"]["thead-ppu"] = {"operators": ["gelu"], "reason": "test"}
    elif problem == "empty-reason":
        spec["exclusions"][0]["reasons"]["copy_"] = " "
    elif problem == "no-direct-proof":
        stack.pop("direct_evidence")
    elif problem == "pending-review":
        records["ascend910", "spmm"][1]["status"] = "complete-pending-review"
    elif problem == "wrong-probe":
        stack["direct_evidence"] = "probes/out/thead_dense_p0_probe.json"
    with pytest.raises(ValueError):
        release._release_sources(release.ROOT, spec)


def test_only_source_approvals_are_restored(catalog):
    affected = [(p, n, evidence) for (p, n), (family, evidence) in catalog.items()
                if family == "ascend" and evidence.get("review_url")]
    assert len(affected) == 11
    assert all(e["status"] == "PASS" for _, _, e in affected)
    assert sum(e["level"] == "C2-routing-boundary" for _, _, e in affected) == 4
    assert not release.approved_entries()


def test_qualified_metadata_cannot_hide_layout_or_alias_errors():
    tensor = {"shape": [1], "dtype": "torch.float32", "values": [1.]}
    assert qualification._output([tensor, True, False], "detach")
    assert not qualification._output([tensor, False, False], "detach")
    assert not qualification._output([tensor, [1, 7]], "empty_strided")
    assert not qualification._output([tensor, [8, 1]], "empty_like")
    meta = {"shape": [], "dtype": "torch.int64", "values": [], "scope": "dropout-zero-metadata"}
    outputs = [tensor, tensor, meta, meta, 4, 4]
    assert qualification._output(outputs, "_efficient_attention_forward")
    assert not qualification._output(outputs[:-1], "_efficient_attention_forward")
    assert not qualification._output([tensor, tensor, {}, {}, 4, 4], "_efficient_attention_forward")


def test_committed_release_page_is_the_generated_one():
    """docs/release.md 是生成后提交的文件，手工改动会让 build_candidate.py --check 失败。"""
    from scripts import build_candidate

    page = release.ROOT / "docs/release.md"
    assert page.read_text() == build_candidate.release_notes(release.candidate_manifest())
