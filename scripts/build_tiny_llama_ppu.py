# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""Deterministic local Llama fixture with a native-attention-supported head size.

Reuses the central C2 tokenizer. Random weights test routing and equality only,
not pretrained model quality. Generated weights belong outside tracked reports.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests/framework_level'))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error('output must be a new directory')
    from _aten_harness import ensure_model
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    import torch
    tokenizer = AutoTokenizer.from_pretrained(ensure_model(), local_files_only=True)
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=256,
                         intermediate_size=512, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4,
                         max_position_embeddings=256, bos_token_id=1,
                         eos_token_id=2, pad_token_id=3)
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    args.out.mkdir(parents=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(args.out)


if __name__ == '__main__':
    main()
