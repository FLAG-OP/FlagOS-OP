"""Standalone vendor eval diagnostic: no project kernel or registration imports."""
import copy
import json
import torch
import torch_br  # noqa: F401
from transformers import BertConfig, BertModel

torch.manual_seed(42)
config = BertConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=1, num_attention_heads=4,
                    max_position_embeddings=32, hidden_dropout_prob=0,
                    attention_probs_dropout_prob=0, attn_implementation="eager")
cpu = BertModel(config).eval()
gpu = copy.deepcopy(cpu).to("supa").eval()
ids = torch.randint(0, 64, (2, 8))
with torch.no_grad():
    expected = cpu(ids).last_hidden_state
    actual = gpu(ids.to("supa")).last_hidden_state.cpu()
gap = (actual-expected).abs().max().item()
print(json.dumps({"diagnostic": "unmodified_vendor_bert_eval", "torch": torch.__version__,
                  "max_abs_vs_cpu": gap, "custom_kernel_imported": False}), flush=True)
torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
