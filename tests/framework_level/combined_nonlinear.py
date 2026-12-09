"""Joint BERT integration of the two developed nonlinear operator families."""
import argparse
from contextlib import nullcontext
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from transformers import BertConfig,BertModel
from ops.layer_norm.kernel.api import CALLS as LN_CALLS
from ops.layer_norm.register import registered as layer_norm_registered
from ops.softmax.kernel.api import initialize_device,CALLS as SM_CALLS
from ops.softmax.register import registered as softmax_registered


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='mlu',choices=['mlu','cuda','supa']);device=initialize_device(parser.parse_args().device)
    key=torch._C._dispatch_key_for_device(device.split(':')[0]);torch.manual_seed(42)
    model=BertModel(BertConfig(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=1,num_attention_heads=4,max_position_embeddings=32,
        hidden_dropout_prob=0,attention_probs_dropout_prob=0,attn_implementation='eager')).to(device).train()
    ids=torch.randint(0,64,(2,8)).to(device);weight=torch.randn(2,8,32).to(device)
    ref=model(ids).last_hidden_state;ref_snapshot=ref.detach().cpu().clone();(ref*weight).sum().backward()
    native_after_backward=(ref.detach().cpu()-ref_snapshot).abs().max().item()
    grads={n:p.grad.cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    ln_before,sm_before=LN_CALLS.copy(),SM_CALLS.copy()
    with layer_norm_registered(key),softmax_registered(key):
        actual=model(ids).last_hidden_state;actual_snapshot=actual.detach().cpu().clone();(actual*weight).sum().backward()
    # Use the existing LayerNorm framework contract; do not claim the isolated
    # Softmax model's tighter thresholds for a graph that also replaces LayerNorm.
    torch.testing.assert_close(actual_snapshot,ref_snapshot,atol=1e-3,rtol=1e-3)
    maximum=0.
    for n,p in model.named_parameters():
        if n in grads:
            torch.testing.assert_close(p.grad.cpu(),grads[n],atol=2e-3,rtol=2e-3)
            maximum=max(maximum,(p.grad.cpu()-grads[n]).abs().max().item())
    calls={'layer_norm':{k:LN_CALLS[k]-ln_before[k] for k in ('forward','backward')},
           'softmax':{k:SM_CALLS[k]-sm_before[k] for k in ('forward','backward')}}
    assert calls['layer_norm']=={'forward':3,'backward':3}
    assert calls['softmax']=={'forward':1,'backward':1}
    model.eval()
    with torch.no_grad():
        if device.split(':')[0]=='supa':
            from ops.layer_norm.integration import biren_eval_aten
            adapter=biren_eval_aten
        else:adapter=lambda model:nullcontext()
        with adapter(model):ref_eval=model(ids).last_hidden_state
        ln_before,sm_before=LN_CALLS.copy(),SM_CALLS.copy()
        with adapter(model),layer_norm_registered(key),softmax_registered(key):got_eval=model(ids).last_hidden_state
        torch.testing.assert_close(got_eval.cpu(),ref_eval.cpu(),atol=1e-3,rtol=1e-3)
        eval_calls={'layer_norm':LN_CALLS['forward']-ln_before['forward'],
                    'softmax':SM_CALLS['forward']-sm_before['forward']}
        assert eval_calls=={'layer_norm':3,'softmax':1}
        after_ln,after_sm=LN_CALLS.copy(),SM_CALLS.copy();model(ids)
        assert LN_CALLS==after_ln and SM_CALLS==after_sm
    print(json.dumps({'status':'PASS','model':'random_tiny_bert','dtype':'float32','seed':42,'device':device,'biren_eval_adapter':device.split(':')[0]=='supa',
        'joint_train_calls':calls,'joint_eval_calls':eval_calls,'gradient_tensors':len(grads),
        'forward_max_abs':(actual_snapshot-ref_snapshot).abs().max().item(),
        'native_output_change_after_backward':native_after_backward,
        'native_output_change_after_custom_run':(ref.detach().cpu()-ref_snapshot).abs().max().item(),
        'custom_output_change_after_backward':(actual.detach().cpu()-actual_snapshot).abs().max().item(),
        'gradient_max_abs':maximum,'tolerance':{'y':[1e-3,1e-3],'grad':[2e-3,2e-3]}}),flush=True)


if __name__=='__main__':main()
