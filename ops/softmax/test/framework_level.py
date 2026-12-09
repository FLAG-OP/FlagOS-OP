"""Offline BERT: actual attention Softmax consumes scoped custom ATen kernels."""
import copy
from contextlib import nullcontext
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from transformers import BertConfig, BertModel
from ops.softmax.kernel.api import CALLS, initialize_device
from ops.softmax.register import registered


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='mlu',choices=['mlu','cuda','supa'])
    DEVICE=initialize_device(parser.parse_args().device)
    records = []
    for seed in (17,42,123):
        torch.manual_seed(seed)
        config = BertConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=1,num_attention_heads=4,
                            max_position_embeddings=32,hidden_dropout_prob=0,
                            attention_probs_dropout_prob=0,attn_implementation='eager')
        model = BertModel(config).to(DEVICE).train()
        ids = torch.randint(0,64,(2,8)).to(DEVICE)
        mask = torch.tensor([[1,1,1,1,1,0,0,0],[1,1,1,1,1,1,1,1]],device=DEVICE)
        weight = torch.randn(2,8,32).to(DEVICE)
        expected = model(ids,attention_mask=mask).last_hidden_state
        (expected*weight).sum().backward()
        grads = {n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        before = CALLS.copy()
        with registered(torch._C._dispatch_key_for_device(DEVICE.split(':')[0])):
            got = model(ids,attention_mask=mask).last_hidden_state
            (got*weight).sum().backward()
        torch.testing.assert_close(got.detach().cpu(),expected.detach().cpu(),atol=1e-4,rtol=1e-4)
        checked = 0
        for n,p in model.named_parameters():
            if n in grads:
                torch.testing.assert_close(p.grad.cpu(),grads[n],atol=2e-4,rtol=2e-4)
                checked += 1
        assert checked > 0 and CALLS['forward'] > before['forward'] and CALLS['backward'] > before['backward']
        train_calls = {k:CALLS[k]-before[k] for k in ('forward','backward')}
        model.eval()
        # torch_br's eval-only LayerNorm shortcut is outside this Softmax test.
        # Keep both reference/custom model paths on the same explicit ATen route.
        if DEVICE.split(':')[0]=='supa':
            from ops.layer_norm.integration import biren_eval_aten
            adapter=biren_eval_aten
        else:adapter=lambda model:nullcontext()
        with torch.no_grad():
            with adapter(model):native_eval = model(ids,attention_mask=mask).last_hidden_state
            before = CALLS.copy()
            with adapter(model),registered(torch._C._dispatch_key_for_device(DEVICE.split(':')[0])):
                custom_eval = model(ids,attention_mask=mask).last_hidden_state
            torch.testing.assert_close(custom_eval.cpu(),native_eval.cpu(),atol=1e-4,rtol=1e-4)
            assert CALLS['forward'] > before['forward']
            eval_calls = CALLS['forward']-before['forward']
            after = CALLS.copy()
            model(ids,attention_mask=mask)
            assert CALLS == after
        records.append({'seed':seed,'train_calls':train_calls,'eval_forward_calls':eval_calls,
                        'gradient_tensors_checked':checked,
                        'output_max_abs':(got.detach().cpu()-expected.detach().cpu()).abs().max().item()})
    print(json.dumps({'status':'PASS','layer':'framework','model':'random_tiny_bert_eager',
                      'eval_layernorm_adapter':DEVICE.split(':')[0]=='supa',
                      'modes':['train_dropout_zero','eval_no_grad'],'records':records}),flush=True)


if __name__=='__main__':main()
