# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""Real vLLM EngineCore consumer with worker snapshots at phase boundaries."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time


def snapshot(worker):
    import os
    import torch
    torch.cuda.synchronize()
    import a1_aten_ops
    result = {'pid': os.getpid(), 'counts': {}, 'registration': {},
              'events': {}, 'overloads': {}}
    for op in ('empty_strided', 'empty_like', 'detach', 'item', '_local_scalar_dense', 'scatter_'):
        c = a1_aten_ops.get_counter(op)
        result['counts'][op] = int(c['n']) if c is not None else 0
        result['registration'][op] = a1_aten_ops.get_reg_info(op)
        result['events'][op] = list(c.hit_times) if c is not None else []
        result['overloads'][op] = ({
            'src': int(c.get('src', 0)), 'value': int(c.get('value', 0)),
        } if c is not None else {'src': 0, 'value': 0})
        if c is not None:
            c._dump()
    result['timestamp'] = __import__('time').time()
    return result


def activate_after_warmup(worker):
    import os
    import a1_aten_ops
    if os.environ.get('FLAGOS_C2_LATE_REGISTER') != '1':
        return []
    return a1_aten_ops.register_all('CUDA', root=os.environ['FLAGOS_TEMPLATES_ROOT'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('output')
    args = ap.parse_args()
    import torch
    from vllm import LLM, SamplingParams
    started = time.time()
    llm = LLM(model=args.model, enforce_eager=True, dtype='float16',
              max_model_len=128, max_num_seqs=4, max_num_batched_tokens=128,
              num_gpu_blocks_override=64, gpu_memory_utilization=0.05,
              tensor_parallel_size=1, enable_prefix_caching=False,
              seed=123, disable_log_stats=True)
    prompts = ['the future of AI is', 'hello world', 'machine learning model',
               'a b c 1 2 3', 'test prompt data', 'the model is bright']
    params = SamplingParams(max_tokens=8, temperature=0.8, top_k=8, top_p=0.9,
                            seed=123, ignore_eos=True, detokenize=False,
                            prompt_logprobs=1)
    phases = {}

    def run_phase(name, iterations):
        before = llm.collective_rpc(snapshot)
        windows, times, outputs = [], [], []
        for _ in range(iterations):
            start = time.time()
            t = time.perf_counter()
            outs = llm.generate(prompts, params, use_tqdm=False)
            times.append(time.perf_counter() - t)
            windows.append([start, time.time()])
            outputs.append([{'prompt': o.prompt, 'prompt_token_ids': o.prompt_token_ids,
                             'tokens': list(o.outputs[0].token_ids),
                             'prompt_logprobs': [None if lp is None else
                                 {str(k): float(v.logprob) for k, v in lp.items()}
                                 for lp in (o.prompt_logprobs or [])]}
                            for o in outs])
        after = llm.collective_rpc(snapshot)
        phases[name] = {'before': before, 'after': after, 'windows': windows,
                        'latency_s': times, 'outputs': outputs}

    run_phase('warmup', 2)
    late_registration = llm.collective_rpc(activate_after_warmup)
    run_phase('correctness', 1)
    run_phase('measured', 5)
    result = {'ok': True, 'engine': 'vllm', 'engine_version': __import__('vllm').__version__,
              'runner_pid': os.getpid(), 'model': args.model, 'prompts': prompts,
              'late_registration': late_registration,
              'init_window': [started, phases['warmup']['windows'][0][0]],
              'phases': phases, 'median_s': statistics.median(phases['measured']['latency_s']),
              'device': torch.cuda.get_device_name(0)}
    Path(args.output).write_text(json.dumps(result, indent=2))
    print('RESULT', args.output, result['median_s'], flush=True)
    # Let vLLM own shutdown; exit errors are not masked by os._exit.


if __name__ == '__main__':
    main()
