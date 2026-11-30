# harness 基线/注入隔离回归（审阅 2026-12-03 第 2 点）。
#
# 曾回归: 父进程已设 FLAGOS_A1_ATEN_INJECT=1 时, `_run(inject=False)`
# 启动的基线子进程仍继承该变量 → 基线也载入注入逻辑, 零注入口径失真。
# 修复后: 基线子进程的注入类变量显式清除; 计数文件指向基线子目录
# （基线零命中由实测记录）; 父进程已开启注入的用例验证隔离。
#
# 本回归（CPU, mock subprocess.run 截获子进程环境）。
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "framework_level"))

import _aten_harness as H  # noqa: E402

COUNT_ENV_VALUES = list(H.COUNT_ENV.values())


@pytest.fixture
def capturing_run(monkeypatch):
    """mock subprocess.run: 截获每次调用的 env 并写出最小 out_json。"""
    captured = []

    def fake_run(cmd, check, env, cwd):
        captured.append({"cmd": cmd, "env": dict(env)})
        out_json = cmd[2]
        Path(out_json).write_text(json.dumps({"output_token_ids": [[1]],
                                              "latency_s": 1.0}))
        return 0

    monkeypatch.setattr(H.subprocess, "run", fake_run)
    return captured


def test_baseline_injection_isolated_from_parent_env(
        capturing_run, monkeypatch, tmp_path):
    """父进程已开启注入 → 基线子进程仍不得携带注入变量。"""
    monkeypatch.setenv("FLAGOS_A1_ATEN_INJECT", "1")   # 父进程已开启注入
    monkeypatch.setenv("FLAGOS_TEMPLATES_ROOT", str(ROOT))
    count_dir = tmp_path / "counts"
    count_dir.mkdir()

    base = H._run("/tmp/m.json", str(tmp_path / "base.json"), inject=False,
                  count_dir=str(count_dir), dispatch_key="CUDA")
    inj = H._run("/tmp/m.json", str(tmp_path / "inj.json"), inject=True,
                 count_dir=str(count_dir), dispatch_key="CUDA")

    assert len(capturing_run) == 2
    base_env, inj_env = capturing_run[0]["env"], capturing_run[1]["env"]
    # 基线: 注入类变量全部清除（即使父进程已开启）
    for var in ("FLAGOS_A1_ATEN_INJECT", "FLAGOS_TEMPLATES_ROOT",
                "A1_DISPATCH_KEY", "FLAGOS_C2_COUNT_DIR"):
        assert var not in base_env, f"基线泄漏 {var}"
    for var in COUNT_ENV_VALUES:
        assert "/base/" in base_env.get(var, ""), \
            f"基线计数未指向 base 子目录: {var}={base_env.get(var)}"
    # 注入计数指向注入目录本体（分列口径）
    assert not "/base/" in inj_env[H.COUNT_ENV["linear"]]
    # 注入: 注入类变量齐备 + 计数指向注入目录
    assert inj_env["FLAGOS_A1_ATEN_INJECT"] == "1"
    assert inj_env[H.COUNT_ENV["linear"]].startswith(str(count_dir))
    _ = base, inj


def test_run_real_vllm_records_baseline_counts(
        capturing_run, monkeypatch, tmp_path):
    """run_real_vllm 的结果携带基线实测计数（缺席/空 = 零命中）。"""
    monkeypatch.setenv("FLAGOS_A1_ATEN_INJECT", "1")
    count_dir = tmp_path / "counts"
    count_dir.mkdir()
    profile = type("P", (), {"name": "p800-kunlunxin-gems5",
                             "dispatch_key": "CUDA"})()
    # CI 无 tokenizers: mock 模型构建（本测试只验证编排与 env 隔离）
    monkeypatch.setattr(H, "ensure_model", lambda: "/tmp/fake_model")
    r = H.run_real_vllm(profile)
    assert "baseline_counts" in r
    assert r["baseline_counts"] == {} or all(
        v == 0 for v in r["baseline_counts"].values())
