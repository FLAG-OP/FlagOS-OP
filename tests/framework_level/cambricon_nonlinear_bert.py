"""Compare native and A1 Softmax + LayerNorm in a tiny, offline BERT."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mlu:0")
    args = parser.parse_args()

    import torch
    import torch_mlu
    from transformers import BertConfig, BertModel
    from ops.layer_norm.kernel.cambricon_triton import CALLS as layer_norm_calls
    from ops.layer_norm.register import register_a1 as register_layer_norm
    from ops.softmax.kernel.cambricon_triton import CALLS as softmax_calls
    from ops.softmax.register import register_a1 as register_softmax

    if torch.device(args.device).type != "mlu":
        parser.error("--device must be an MLU")
    torch.manual_seed(42)
    config = BertConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, max_position_embeddings=32, hidden_dropout_prob=0,
        attention_probs_dropout_prob=0, attn_implementation="eager",
    )
    model = BertModel(config).to(args.device)
    tokens = torch.randint(0, 64, (2, 8)).to(args.device)
    weight = torch.randn(2, 8, 32).to(args.device)

    def train_pass():
        model.train()
        model.zero_grad(set_to_none=True)
        output = model(tokens).last_hidden_state
        snapshot = output.detach().cpu().clone()
        (output * weight).sum().backward()
        gradients = {
            name: param.grad.detach().cpu().clone()
            for name, param in model.named_parameters() if param.grad is not None
        }
        return snapshot, gradients

    def eval_pass():
        model.eval()
        with torch.inference_mode():
            return model(tokens).last_hidden_state.cpu()

    native_output, native_gradients = train_pass()
    native_eval = eval_pass()
    register_layer_norm("AutogradPrivateUse1", platform="cambricon")
    register_softmax("AutogradPrivateUse1", platform="cambricon")
    layer_norm_calls.clear()
    softmax_calls.clear()
    output, gradients = train_pass()
    train_hits = {
        name: {phase: calls[phase] for phase in ("forward", "backward")}
        for name, calls in (("layer_norm", layer_norm_calls), ("softmax", softmax_calls))
    }
    layer_norm_calls.clear()
    softmax_calls.clear()
    eval_output = eval_pass()
    eval_hits = {"layer_norm": layer_norm_calls["forward"], "softmax": softmax_calls["forward"]}

    torch.testing.assert_close(output, native_output, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(eval_output, native_eval, atol=1e-3, rtol=1e-3)
    assert gradients.keys() == native_gradients.keys() and gradients
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradient, native_gradients[name], atol=2e-3, rtol=2e-3)
    assert train_hits["layer_norm"] == {"forward": 3, "backward": 3}, train_hits
    assert train_hits["softmax"] == {"forward": 1, "backward": 1}, train_hits
    assert eval_hits == {"layer_norm": 3, "softmax": 1}, eval_hits
    print(json.dumps({
        "status": "PASS", "profile": "cambricon", "device": args.device, "seed": 42,
        "torch": torch.__version__, "torch_mlu": torch_mlu.__version__,
        "train_hits": train_hits, "eval_hits": eval_hits, "gradient_tensors": len(gradients),
        "forward_max_abs": (output - native_output).abs().max().item(),
        "eval_max_abs": (eval_output - native_eval).abs().max().item(),
        "gradient_max_abs": max(
            (gradient - native_gradients[name]).abs().max().item()
            for name, gradient in gradients.items()
        ),
    }), flush=True)


if __name__ == "__main__":
    main()
