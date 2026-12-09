"""Offline BERT inference: measured call hits, output, and adapter restoration."""
import argparse
import copy
import json
import sys
from contextlib import nullcontext
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from transformers import BertConfig, BertModel
from ops.layer_norm.kernel.api import CALLS, initialize_device
from ops.layer_norm.register import registered
from ops.layer_norm.integration import biren_eval_aten


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="supa")
    device = initialize_device(parser.parse_args().device)
    torch.manual_seed(42)
    config = BertConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=1, num_attention_heads=4,
                        max_position_embeddings=32, hidden_dropout_prob=0,
                        attention_probs_dropout_prob=0, attn_implementation="eager")
    cpu = BertModel(config).eval()
    model = copy.deepcopy(cpu).to(device).eval()
    ids = torch.randint(0, 64, (2, 8))
    modules = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]
    originals = [m.forward for m in modules]
    before = CALLS.copy()
    with torch.no_grad():
        expected_cpu = cpu(ids).last_hidden_state
        vendor_eval = model(ids.to(device)).last_hidden_state
        # Keep the vendor shortcut result as a diagnostic. Compare correctness
        # against CPU and native ATen independently; vendor eval has its own bug.
        native_adapter = biren_eval_aten(model) if torch.device(device).type == "supa" else nullcontext()
        with native_adapter:
            expected_native = model(ids.to(device)).last_hidden_state
        adapter = biren_eval_aten(model) if torch.device(device).type == "supa" else nullcontext()
        with registered(torch._C._dispatch_key_for_device(torch.device(device).type)), adapter:
            actual = model(ids.to(device)).last_hidden_state
        print(json.dumps({"diagnostic": "eval_comparison", "custom_cpu_max_abs":
                          (actual.cpu()-expected_cpu).abs().max().item(),
                          "vendor_cpu_max_abs": (vendor_eval.cpu()-expected_cpu).abs().max().item(),
                          "forward_hits": CALLS["forward"]-before["forward"]}), flush=True)
        torch.testing.assert_close(actual.cpu(), expected_native.cpu(), atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(expected_native.cpu(), expected_cpu, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(actual.cpu(), expected_cpu, atol=1e-3, rtol=1e-3)
        assert not actual.requires_grad
        assert CALLS["forward"] - before["forward"] == len(modules)
        assert CALLS["backward"] == before["backward"]
        assert all(m.forward == original for m, original in zip(modules, originals))
        restored = model(ids.to(device)).last_hidden_state
        torch.testing.assert_close(restored.cpu(), vendor_eval.cpu(), atol=0, rtol=0)
    # 异常退出也要恢复，不能把适配遗留给后面的实验。
    try:
        with biren_eval_aten(model):
            raise RuntimeError("restoration probe")
    except RuntimeError:
        pass
    assert all(m.forward == original for m, original in zip(modules, originals))
    print(json.dumps({"status": "PASS", "model": "random_tiny_bert", "mode": "eval_no_grad",
                      "device": device, "forward_hits": CALLS["forward"]-before["forward"],
                      "cpu_max_abs": (actual.cpu()-expected_cpu).abs().max().item(),
                      "native_max_abs": (actual.cpu()-expected_native.cpu()).abs().max().item(),
                      "vendor_eval_cpu_max_abs": (vendor_eval.cpu()-expected_cpu).abs().max().item(),
                      "comparison": "CPU and same-device native ATen; vendor eval diagnostic only",
                      "adapter_restored": True}), flush=True)


if __name__ == "__main__":
    main()
