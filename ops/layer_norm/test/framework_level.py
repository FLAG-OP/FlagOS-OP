"""Offline, randomly initialized BERT consumes the registered LayerNorm."""
import copy
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from transformers import BertConfig, BertModel
from ops.layer_norm.kernel.api import CALLS, initialize_device
from ops.layer_norm.register import registered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    device = initialize_device(parser.parse_args().device)
    torch.manual_seed(42)
    config = BertConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=1, num_attention_heads=4,
                        max_position_embeddings=32, hidden_dropout_prob=0,
                        attention_probs_dropout_prob=0, attn_implementation="eager")
    # Training mode exercises ATen autograd. torch_br replaces eval LayerNorm
    # with an inference-only vendor op; dropout remains zero for determinism.
    cpu = BertModel(config).train()
    gpu = copy.deepcopy(cpu).to(device).train()
    ids = torch.randint(0, 64, (2, 8))
    expected = cpu(ids).last_hidden_state
    loss_weight = torch.randn_like(expected)
    (expected * loss_weight).sum().backward()
    native_gpu = gpu(ids.to(device)).last_hidden_state
    (native_gpu * loss_weight.to(device)).sum().backward()
    native_gradients = {name: p.grad.detach().clone() for name, p in gpu.named_parameters()
                        if "LayerNorm" in name}
    cpu_gap = (native_gpu.detach().cpu() - expected.detach()).abs().max().item()
    gpu.zero_grad(set_to_none=True)
    before = CALLS.copy()
    with registered(torch._C._dispatch_key_for_device(torch.device(device).type)):
        actual = gpu(ids.to(device)).last_hidden_state
        (actual * loss_weight.to(device)).sum().backward()
    torch.testing.assert_close(actual.cpu(), native_gpu.cpu(), atol=1e-3, rtol=1e-3)
    count = 0
    for (name, ref), (_, got) in zip(cpu.named_parameters(), gpu.named_parameters()):
        if "LayerNorm" in name:
            torch.testing.assert_close(got.grad.cpu(), native_gradients[name].cpu(), atol=2e-3, rtol=2e-3)
            count += 1
    assert count > 0
    assert CALLS["forward"] > before["forward"] and CALLS["backward"] > before["backward"]
    print(json.dumps({"status": "PASS", "model": "random_tiny_bert", "layernorm_parameters": count,
                      "native_model_cpu_max_abs": cpu_gap,
                      "comparison": "custom vs same-device native model", "mode": "train_dropout_zero",
                      "calls": dict(CALLS)}), flush=True)


if __name__ == "__main__":
    main()
