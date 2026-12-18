"""Shared SDPA two-output autograd, used by source and installed adapters."""
import os
import torch

try:
    from ..reference import _softmax01
except ImportError:
    from reference import _softmax01


def forward(fn, impl, ctx, query, key, value, attn_mask, dropout_p, is_causal,
         dropout_mask, scale, enable_gqa):
    """autograd.Function 前向（impl 由调用方绑定，见 register_a1）。

    抽成模块级函数的原因: 一个进程常注册多个 key（npu=triton + CPU=torch
    供 gradcheck/F.sdpa），若 forward 读共享类属性会互相覆盖。
    """
    fast_state = None
    if impl == "p800":
        out, probs, lse, philox_seed, philox_offset, fast_scale = fn(
            query, key, value, attn_mask, 0.0, is_causal, None,
            scale=scale, enable_gqa=enable_gqa, return_aux=True,
        )
        if lse is not None:
            fast_state = (lse, philox_seed, philox_offset, fast_scale)
    else:
        out, probs = fn(query, key, value, attn_mask, 0.0, is_causal, None,
                        scale=scale, enable_gqa=enable_gqa)

    keep = None
    if dropout_p > 0.0:
        Hq, Hkv = query.shape[1], value.shape[1]
        vv = (value.repeat_interleave(Hq // Hkv, dim=1)
              if (Hq != Hkv and enable_gqa) else value)
        if dropout_mask is None:
            # 随机路径（native）: P 与 O 同乘 keep/(1-p)，自洽
            keep = (torch.rand(probs.shape, device=probs.device)
                    >= dropout_p).to(probs.dtype)
            probs = probs * (keep / (1.0 - dropout_p))
            out = torch.matmul(probs, vv)
        else:
            # 显式路径（native）: keep=(mask!=0)，返回的 P 不缩放、O 缩放
            keep = (dropout_mask != 0).to(probs.dtype).broadcast_to(
                probs.shape)
            probs = probs * keep
            out = torch.matmul(probs / (1.0 - dropout_p), vv)

    # P800 no-dropout fast path can reuse vendor output/LSE/philox state in a
    # fused aten backward. Dropout rewrites out above, so it must use the
    # generic mathematical route.
    ctx.p800_fast = (
        fast_state is not None
        and dropout_p == 0.0
        and os.environ.get("SDPA_MATH_P800_FUSED_BWD", "1") != "0"
    )
    if ctx.p800_fast:
        lse, philox_seed, philox_offset, fast_scale = fast_state
        ctx.fast_scale = fast_scale
        ctx.save_for_backward(
            query, key, value, out, probs, lse, philox_seed, philox_offset,
        )
    else:
        ctx.save_for_backward(query, key, value)
    ctx.attn_mask = attn_mask
    ctx.keep = keep                 # None 或 0/1 张量（随机路径在此自持）
    ctx.dropout_p = dropout_p
    ctx.drop_explicit = dropout_mask is not None
    ctx.is_causal = is_causal
    ctx.scale = scale
    ctx.enable_gqa = enable_gqa
    return out, probs


def _p800_fast_backward(ctx, dout, dprobs):
    """P800 fused output backward plus exact probability-map Jacobian.

    The vendor efficient-attention backward covers the ``dout`` path.  The
    second output contract still requires an explicit ``dprobs`` path; its
    softmax Jacobian is computed from the already materialized P.  Keeping the
    two paths split avoids replaying the full output math in Python.
    """
    (query, key, value, output, probs, lse, philox_seed,
     philox_offset) = ctx.saved_tensors

    dq = dk = dv = None
    if dout is not None:
        grads = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
            dout, query, key, value, None, output, lse,
            philox_seed, philox_offset, 0.0,
            [True, True, True, False], ctx.is_causal,
            scale=ctx.fast_scale,
        )
        dq, dk, dv = grads[0], grads[1], grads[2]

    if dprobs is None:
        return (dq, dk, dv, None, None, None, None, None, None)

    # P was materialized by the forward, so dprobs does not require replaying
    # QK just to reconstruct the probability map.
    p32 = probs.float()
    dp = dprobs.float()
    ds = p32 * (dp - (dp * p32).sum(dim=-1, keepdim=True))
    ds *= ctx.fast_scale

    _, Hq, _, D = query.shape
    _, Hkv, _, _ = key.shape
    gqa = Hq // Hkv
    q32 = query.float()
    k32 = key.float()
    if gqa != 1:
        k32 = k32.repeat_interleave(gqa, dim=1)
    dq_probs = torch.matmul(ds, k32)
    dk_probs = torch.matmul(ds.transpose(-1, -2), q32)
    if gqa != 1:
        dk_probs = dk_probs.reshape(
            key.shape[0], Hkv, gqa, key.shape[2], D).sum(dim=2)
    if dv is None:
        dv = torch.zeros_like(value)

    dq = dq_probs if dq is None else dq.float() + dq_probs
    dk = dk_probs if dk is None else dk.float() + dk_probs
    return (
        dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype),
        None, None, None, None, None, None,
    )


class SDPAMathFunction(torch.autograd.Function):
    """forward=自研实现（triton/torch）; backward=fp32 数学梯度。

    算子有两个输出 (out, attn_probs)，backward 因此接收两份梯度:
    do    → 经 O = (P0⊙a_out)@V 回传（dV = (P0⊙a_out)ᵀ·do）
    dprobs→ 作用在返回的概率图（P0⊙a_ret）上（蒸馏/熵正则类消费方会用）
    两路在 softmax 雅可比处汇合（雅可比用**预 dropout** 的 P0）。

    dropout 统一在本层落地（impl 一律以 dropout_p=0 调用），原因:
      · 随机 keep 掩码在此生成一次 → 反向复用同一张（完全确定）;
      · native 的两条 dropout 规则（显式/随机，见 reference 顶注）只需在
        这里实现一遍，不会与三个 kernel 层实现各写一份。
    代价: 经注册路径的 dropout 调用，O=P@V 走 ATen 而非 fused triton PV
    （仅 dropout_p>0 时发生，dropout 不是本算子的性能路径）。
    """

    @staticmethod
    def backward(ctx, dout, dprobs):
        if getattr(ctx, "p800_fast", False):
            return _p800_fast_backward(ctx, dout, dprobs)
        # 数学梯度（fp32，与 reference 同层）:
        #   S = scale·QKᵀ(+mask);  P0 = softmax(S)
        #   前向: 返回 P = P0⊙a_ret ;  O = (P0⊙a_out)@V
        #     随机路径 a_out = a_ret = keep/(1-p)
        #     显式路径 a_out = keep/(1-p), a_ret = keep      ← native 两条规则
        #   dV = (P0⊙a_out)ᵀ·dO
        #   dP0 = (dO·Vᵀ)⊙a_out + dprobs⊙a_ret
        #   dS = P0 ⊙ (dP0 − rowsum(dP0⊙P0))     softmax 雅可比（用 P0）
        #   dQ = scale·dS·K ;  dK = scale·dSᵀ·Q ;  dmask = dS（可微 float mask）
        # bool mask / causal 的遮蔽位 P0=0 → dS=0，梯度自动正确;
        # dropout 的 keep 是 0/1 指示（不可微）→ 对 dropout_mask 返回 None
        query, key, value = ctx.saved_tensors
        mask = ctx.attn_mask
        keep = ctx.keep

        B, Hq, Sq, D = query.shape
        _, Hkv, Skv, _ = key.shape
        gqa = Hq // Hkv

        # fp64 输入用 fp64 累积（gradcheck 需要），其余 fp32（与 native
        # "内部全程 fp32"一致）
        acc = torch.float64 if query.dtype == torch.float64 else torch.float32
        q = query.to(acc)
        k = key.to(acc)
        v = value.to(acc)
        if gqa != 1:
            k = k.repeat_interleave(gqa, dim=1)
            v = v.repeat_interleave(gqa, dim=1)

        s = ctx.scale if ctx.scale is not None else D ** -0.5
        if isinstance(s, torch.Tensor):
            s = float(s)

        scores = torch.matmul(q, k.transpose(-1, -2)) * s
        if ctx.is_causal:
            causal = torch.tril(torch.ones(Sq, Skv, dtype=torch.bool,
                                           device=q.device))
            scores = scores.masked_fill(~causal, float("-inf"))
        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask.to(acc)
        p = _softmax01(scores)                       # P0（预 dropout）
        if keep is None:
            a_out = a_ret = None                     # 无 dropout: 乘子 1
            pd_out = p                               # 前向乘 V 的概率
        else:
            inv = keep / (1.0 - ctx.dropout_p)       # keep/(1-p)
            a_out = inv
            a_ret = inv if not ctx.drop_explicit else keep
            pd_out = p * inv                         # 前向乘 V 的概率

        dO = dout.to(acc) if dout is not None else None
        dPd = dprobs.to(acc) if dprobs is not None else None

        dv = (torch.matmul(pd_out.transpose(-1, -2), dO) if dO is not None
              else torch.zeros_like(v))
        dP0 = torch.zeros_like(p)
        if dO is not None:
            g = torch.matmul(dO, v.transpose(-1, -2))     # dO·Vᵀ
            dP0 = g if a_out is None else g * a_out
        if dPd is not None:
            dP0 = dP0 + (dPd if a_ret is None else dPd * a_ret)

        da = p * (dP0 - (dP0 * p).sum(dim=-1, keepdim=True))  # dS
        dq = torch.matmul(da, k) * s
        dk = torch.matmul(da.transpose(-1, -2), q) * s

        if gqa != 1:
            dk = dk.reshape(B, Hkv, gqa, Skv, D).sum(dim=2)
            dv = dv.reshape(B, Hkv, gqa, Skv, D).sum(dim=2)

        d_mask = None
        if (mask is not None and mask.dtype != torch.bool
                and mask.requires_grad):
            d_mask = da.sum_to_size(mask.shape).to(mask.dtype)

        return (dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype),
                d_mask, None, None, None, None, None)


def apply(fn, impl, query, key, value, attn_mask=None, dropout_p=0.0,
          is_causal=False, dropout_mask=None, *, scale=None, enable_gqa=False):
    """Preserve ATen defaults and bind a forward implementation per invocation."""
    if not torch.is_grad_enabled():
        return fn(query, key, value, attn_mask, dropout_p, is_causal,
                  dropout_mask, scale=scale, enable_gqa=enable_gqa)

    class Bound(SDPAMathFunction):
        @staticmethod
        def forward(ctx, query, key, value, mask, dropout, causal, dropmask,
                    scale, gqa):
            return forward(fn, impl, ctx, query, key, value, mask, dropout,
                           causal, dropmask, scale, gqa)

    return Bound.apply(query, key, value, attn_mask, dropout_p, is_causal,
                       dropout_mask, scale, enable_gqa)
