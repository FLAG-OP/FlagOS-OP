#!/usr/bin/env python3
# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""Real vLLM foundation-op C2: independent runs and per-op acceptance.

Uses the existing sitecustomize/A1 counters and c2_acceptance.decide. Native
baseline never enables A1 or FlagGems. No synthetic op probes count as C2 hits.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
# detach is split out of real-engine C2 per review: aten override breaks cuda
# FakeTensor and a global dispatch-mode observer breaks vLLM custom ops.
OPS = ('empty_strided', 'empty_like', 'item', '_local_scalar_dense', 'scatter_')


def compare(base, inj):
    errors, diffs = [], []
    expected = base.get('prompts', [])
    if not expected or len(set(expected)) != len(expected) or inj.get('prompts') != expected:
        errors.append('expected prompt identities invalid')
    batches = []
    for run in (base, inj):
        outputs = run.get('phases', {}).get('correctness', {}).get('outputs', [])
        batch = outputs[0] if len(outputs) == 1 else []
        if len(batch) != len(expected) or not batch:
            errors.append('missing correctness outputs')
        for i, row in enumerate(batch):
            if i >= len(expected) or row.get('prompt') != expected[i]:
                errors.append('prompt identity mismatch')
            if not row.get('tokens') or not all(isinstance(t, int) and t >= 0 for t in row['tokens']):
                errors.append('empty/invalid generated tokens')
        batches.append(batch)
    match = not errors
    if not errors:
        for a, b in zip(*batches):
            match &= a['tokens'] == b['tokens'] and a['prompt_token_ids'] == b['prompt_token_ids']
            pa, pb = a.get('prompt_logprobs', []), b.get('prompt_logprobs', [])
            if len(pa) != len(pb) or not pa:
                errors.append('prompt logprob evidence missing')
                continue
            for x, y in zip(pa, pb):
                if x is None or y is None:
                    if x != y: errors.append('logprob missing on one side')
                    continue
                if x.keys() != y.keys(): errors.append('logprob token identities differ')
                for k in x.keys() & y.keys():
                    if not math.isfinite(x[k]) or not math.isfinite(y[k]):
                        errors.append('nonfinite logprob')
                    else:
                        diffs.append(abs(x[k]-y[k]))
    if not diffs:
        errors.append('no comparable prompt logprobs')
    return {'evidence_complete': not errors, 'evidence_errors': errors,
            'correctness_verdict': 'PASS' if match and not errors else 'FAIL',
            'prompt_logprob_same_path': {'max_abs_diff': max(diffs) if diffs else None}}


def summarize(base, inj, selected):
    from c2_acceptance import decide
    cb = compare(base, inj)
    for phase in base.get('phases', {}).values():
        for row in phase.get('after', []):
            if any(row.get('counts', {}).values()) or any(row.get('registration', {}).values()):
                cb['evidence_complete'] = False
                cb['correctness_verdict'] = 'FAIL'
                cb['evidence_errors'].append('baseline contains target registration/hits')
    def latency(run):
        samples = run.get('phases', {}).get('measured', {}).get('latency_s', [])
        if len(samples) != 5 or any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in samples):
            return None
        return statistics.median(samples)
    bt, it = latency(base), latency(inj)
    ratio = it / bt if bt is not None and it is not None else None
    perf = {'ratio': ratio, 'gate_verdict': 'OK' if ratio is not None and ratio <= 1.2 else
            'WARN' if ratio is not None and ratio <= 1.3 else 'FAIL'}
    results = {}
    for op in selected:
        counts, consistent, pids = {}, True, set()
        raw_total, gap_total = 0, 0
        overloads = {'src': 0, 'value': 0}
        overload_raw = 0
        for phase in ('warmup', 'correctness', 'measured'):
            p = inj.get('phases', {}).get(phase, {})
            before = {r['pid']: r for r in p.get('before', [])}
            after = {r['pid']: r for r in p.get('after', [])}
            if not before or before.keys() != after.keys(): consistent = False
            windows = p.get('windows', [])
            if not windows or any(len(w) != 2 or w[1] < w[0] for w in windows):
                consistent = False
            total = 0
            for pid, row in after.items():
                pids.add(pid)
                if pid == inj.get('runner_pid'): consistent = False
                if phase != 'warmup' and not (row.get('registration', {}).get(op) or {}).get('counter_passed'): consistent = False
                first = before.get(pid, {}).get('counts', {}).get(op, 0)
                last = row['counts'].get(op, 0)
                delta = last - first
                if delta < 0: consistent = False
                events = row.get('events', {}).get(op, [])
                prior = before.get(pid, {}).get('events', {}).get(op, [])
                if len(events) != last or len(prior) != first or events[:first] != prior:
                    consistent = False
                hits = events[first:last]
                inside = sum(any(w[0] <= t <= w[1] for w in windows) for t in hits)
                total += inside
                raw_total += delta
                gap_total += len(hits) - inside
                ov = row.get('overloads', {}).get(op, {}) or {}
                ovb = before.get(pid, {}).get('overloads', {}).get(op, {}) or {}
                for kind in ('src', 'value'):
                    d = int(ov.get(kind, 0)) - int(ovb.get(kind, 0))
                    if d < 0: consistent = False
                    overloads[kind] += d
                overload_raw += (int(ov.get('src', 0)) + int(ov.get('value', 0))
                                 - int(ovb.get('src', 0)) - int(ovb.get('value', 0)))
            counts[phase] = total
        counts['snapshot_gap'] = gap_total
        total = sum(counts.values())
        consistent = consistent and total == raw_total
        if op == 'scatter_':
            # Only scatter_ registers per-overload counters; their sum must
            # equal the raw family delta for the attribution to be trustworthy.
            consistent = consistent and overload_raw == raw_total
        s = {'baseline': {'rc': base.get('rc'), 'ok': base.get('ok')},
             'inject': {'rc': inj.get('rc'), 'ok': inj.get('ok')},
             'forward_hits': counts.get('correctness', 0)+counts.get('measured', 0),
             'correctness': cb, 'perf': perf,
             'hit_attribution': {'by_role': {'engine/worker': counts}, 'worker_pids': sorted(pids)},
             'hit_attribution_check': {'consistent': consistent, 'hits_total': raw_total,
                                       'phase_attributed_total': total}}
        s['init_hits'] = sum(r.get('counts', {}).get(op, 0) for r in
                            inj.get('phases', {}).get('warmup', {}).get('before', []))
        s['overload_hits'] = overloads if op == 'scatter_' else None
        s['decision'] = decide(s)
        results[op] = s
    for op in ('detach', 'detach_', 'result_type'):
        results[op] = {
            'status': 'SPLIT_OUT' if op == 'detach' else 'NOT_APPLICABLE_A1',
            'evidence_level': 'C1',
            'reason': ('Real-engine C2 split out per review: aten override '
                       'breaks cuda FakeTensor; dispatch-mode observer breaks '
                       'vLLM custom_function_call. Kept C1.'
                       if op == 'detach' else
                       'Project direct-only API; native engine calls do not '
                       'establish consumption of this package implementation.')}
    return results


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--ops', default=','.join(OPS))
    ap.add_argument('--model', default=None)
    ap.add_argument('--summary-only', action='store_true')
    ap.add_argument('--sampler', choices=('default', 'torch'), default='default')
    ap.add_argument('--late-register', action='store_true', help='Register in the actual worker after native warmup; explicitly distinct deployment mode')
    args = ap.parse_args()
    folder = args.out.resolve()
    if not args.summary_only and folder.exists() and any(folder.iterdir()):
        ap.error('Use a fresh output directory; old outputs must not be reused')
    folder.mkdir(parents=True, exist_ok=True)
    selected = args.ops.split(',')
    assert selected and all(op in OPS for op in selected)
    if not args.summary_only:
        source_paths = ['injection/a1_aten_ops.py', 'injection/sitecustomize.py',
                        'scripts/foundation_c2_collect.py',
                        'tests/framework_level/_foundation_runner.py']
        source_paths += [str(p.relative_to(ROOT)) for op in OPS for p in (ROOT/'ops'/op).rglob('*.py')]
        (folder/'source-identity.json').write_text(json.dumps({
            p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_paths}, indent=2))
        if args.model:
            model = Path(args.model).resolve()
        else:
            sys.path.insert(0, str(ROOT/'tests/framework_level'))
            from _aten_harness import ensure_model
            model = folder/'model'
            if not model.exists(): shutil.copytree(ensure_model(), model)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model.iterdir() if p.is_file()}
        (folder/'model-identity.json').write_text(json.dumps({'path':str(model), 'sha256':hashes},indent=2))
        for mode in ('baseline', 'inject'):
            env = os.environ.copy()
            for key in list(env):
                if key.startswith(('FLAGOS_A1', 'FLAGOS_C2', 'A1_')) or key == 'FLAGOS_TEMPLATES_A1_INJECT':
                    env.pop(key)
            env.update(PYTHONPATH=f'{ROOT}/injection:{ROOT}', VLLM_USE_V1='1', USE_FLAGGEMS='0',
                       VLLM_ALLOW_INSECURE_SERIALIZATION='1', CUDA_VISIBLE_DEVICES='0')
            if args.sampler == 'torch': env['VLLM_USE_FLASHINFER_SAMPLER'] = '0'
            if mode == 'inject':
                env.update(FLAGOS_A1_ATEN_INJECT='0' if args.late_register else '1', FLAGOS_A1_PACKAGE_IMPORT='1',
                           FLAGOS_A1_OPS=','.join(selected), A1_PLATFORM='thead-ppu', A1_DISPATCH_KEY='CUDA',
                           FLAGOS_TEMPLATES_ROOT=str(ROOT), FLAGOS_C2_COUNT_DIR=str(folder/'counts'),
                           FLAGOS_C2_RUN_ID=folder.name, FLAGOS_C2_DUMP_MODE='atexit')
                if args.late_register:
                    env['FLAGOS_C2_LATE_REGISTER'] = '1'
            cmd = [sys.executable,str(ROOT/'tests/framework_level/_foundation_runner.py'),str(model),str(folder/f'{mode}.json')]
            with (folder/f'{mode}.log').open('w') as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                try: rc=proc.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    import signal
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    rc=124
            path=folder/f'{mode}.json'
            d=json.loads(path.read_text()) if path.exists() else {'ok':False}
            d['rc']=rc
            path.write_text(json.dumps(d,indent=2))
            print(mode,'rc',rc,flush=True)
            if rc: break
    runs={m:json.loads((folder/f'{m}.json').read_text()) if (folder/f'{m}.json').exists() else {'ok':False,'rc':None}
          for m in ('baseline','inject')}
    results=summarize(runs['baseline'],runs['inject'],selected)
    result={'profile':'thead-ppu-sail161','consumer':'vllm-v1-tiny-llama', 'sampler':args.sampler,
            'late_register': args.late_register,
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'ops':results}
    (folder/'summary.json').write_text(json.dumps(result,indent=2))
    for op,s in results.items():print(op,s.get('decision',{}).get('acceptance_status',s.get('status')))
    return max(s['decision']['exit_code'] for s in results.values() if 'decision' in s)


if __name__=='__main__':
    raise SystemExit(main())
