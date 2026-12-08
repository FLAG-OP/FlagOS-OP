# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""Reject incomplete C2 evidence instead of interpreting it as success."""
import copy
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('foundation_c2', Path(__file__).resolve().parents[2] / 'scripts/foundation_c2_collect.py')
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


def run():
    output = {'prompt': 'hello', 'prompt_token_ids': [1, 2], 'tokens': [3],
              'prompt_logprobs': [None, {'2': -1.0}]}
    phases = {}
    for i, phase in enumerate(('warmup', 'correctness', 'measured')):
        phases[phase] = {'outputs': [[copy.deepcopy(output)]], 'latency_s': [1.] * 5,
                         'windows': [[i, i+1]],
                         'before': [{'pid': 2, 'counts': {'scatter_': i}, 'overloads': {'scatter_': {'src': i, 'value': 0}}, 'events': {'scatter_': [j+0.5 for j in range(i)]}, 'registration': {'scatter_': {'counter_passed': True}}}],
                         'after': [{'pid': 2, 'counts': {'scatter_': i+1}, 'overloads': {'scatter_': {'src': i+1, 'value': 0}}, 'events': {'scatter_': [j+0.5 for j in range(i+1)]}, 'registration': {'scatter_': {'counter_passed': True}}}]}
    return {'ok': True, 'rc': 0, 'prompts': ['hello'], 'runner_pid': 1, 'phases': phases}


def baseline():
    x = run()
    for p in x['phases'].values():
        for row in p['before'] + p['after']:
            row['counts'] = {'scatter_': 0}
            row['overloads'] = {'scatter_': {'src': 0, 'value': 0}}
            row['events'] = {'scatter_': []}
            row['registration'] = {}
    return x


def test_complete():
    assert h.summarize(baseline(), run(), ['scatter_'])['scatter_']['decision']['exit_code'] == 0


def test_missing_output():
    x = run()
    x['phases']['correctness']['outputs'] = []
    assert not h.compare(run(), x)['evidence_complete']


def test_nonfinite_logprob():
    x = run()
    x['phases']['correctness']['outputs'][0][0]['prompt_logprobs'][1]['2'] = float('nan')
    assert not h.compare(run(), x)['evidence_complete']


def test_missing_timing():
    x = run()
    x['phases']['measured']['latency_s'] = []
    s = h.summarize(baseline(), x, ['scatter_'])['scatter_']
    assert s['perf']['gate_verdict'] == 'FAIL'
    assert s['decision']['exit_code'] != 0


def test_zero_measured_hits():
    x = run()
    x['phases']['measured']['after'] = x['phases']['measured']['before']
    assert h.summarize(baseline(), x, ['scatter_'])['scatter_']['decision']['exit_code'] != 0


def test_runner_hits_not_engine():
    x = run()
    x['runner_pid'] = 2
    assert h.summarize(baseline(), x, ['scatter_'])['scatter_']['decision']['exit_code'] != 0


def test_missing_events_rejected():
    x = run()
    x['phases']['measured']['after'][0]['events'] = {}
    assert h.summarize(baseline(), x, ['scatter_'])['scatter_']['decision']['exit_code'] != 0


def test_rpc_only_hits_not_forward():
    x = run()
    x['phases']['measured']['windows'] = [[2.6, 2.9]]
    s = h.summarize(baseline(), x, ['scatter_'])['scatter_']
    assert s['hit_attribution']['by_role']['engine/worker']['measured'] == 0
    assert s['decision']['exit_code'] != 0


def test_contaminated_baseline():
    assert h.summarize(run(), run(), ['scatter_'])['scatter_']['decision']['exit_code'] != 0
