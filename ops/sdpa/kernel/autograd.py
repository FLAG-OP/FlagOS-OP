"""SDPA autograd shared by installed adapters and backend mask gradients."""
import torch


class SDPA(torch.autograd.Function):
    """forward=Triton kernel; backward=fp32 数学梯度（无 Triton bwd）。"""

    @staticmethod
    def forward(ctx, query, key, value, attn_mask, dropout_p, is_causal,
                scale, enable_gqa, fn):
        ctx.save_for_backward(query, key, value)
        ctx.attn_mask = attn_mask
        ctx.dropout_p = dropout_p
        ctx.is_causal = is_causal
        ctx.scale = scale
        ctx.enable_gqa = enable_gqa
        return fn(query, key, value, attn_mask, dropout_p, is_causal,
                  scale, enable_gqa)

    @staticmethod
    def backward(ctx, do):
        # 标准 SDPA 梯度（无 dropout）:
        #   A = QKᵀ·s + B;  P = softmax(A);  O = PV
        #   dV = Pᵀ dO;  dP = dO Vᵀ;  dA = P ⊙ (dP − rowsum(dP⊙P))
        #   dQ = (dA·s) K;  dK = (dA·s)ᵀ Q;  dB = dA（加性 mask 时）
        # bool mask / causal 的遮蔽位 P=0 → dA=0，梯度自动正确
        query, key, value = ctx.saved_tensors
        B_, Hq, Sq, D = query.shape
        _, Hkv, Skv, _ = key.shape
        gqa_rep = Hq // Hkv

        q = query.float()
        k = key.float()
        v = value.float()
        do = do.float()
        s = ctx.scale if ctx.scale is not None else D ** -0.5

        if gqa_rep != 1:
            k = k.repeat_interleave(gqa_rep, dim=1)
            v = v.repeat_interleave(gqa_rep, dim=1)

        # 分步构造（与 reference 完全同路，保证语义一致）
        scores = torch.matmul(q, k.transpose(-1, -2)) * s
        if ctx.is_causal:
            # 非方阵同为左上 tril（PR36 条目 4 拆掉 Sq==Skv 门: 原门在
            # 非方阵 causal 上静默不折 causal，梯度实测与参考差 4.68，
            # 见 probes/out/thead_nonsq_causal_probe.json a1_math_backward_gate）
            causal = torch.tril(torch.ones(Sq, Skv, dtype=torch.bool,
                                           device=q.device))
            scores = scores.masked_fill(~causal, float("-inf"))
        if ctx.attn_mask is not None:
            if ctx.attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~ctx.attn_mask, float("-inf"))
            else:
                scores = scores + ctx.attn_mask.float()
        p = torch.softmax(scores, dim=-1)

        dv = torch.matmul(p.transpose(-1, -2), do)          # (B,H,Skv,D)
        dp = torch.matmul(do, v.transpose(-1, -2))          # (B,H,Sq,Skv)
        da = p * (dp - (dp * p).sum(dim=-1, keepdim=True))  # softmax 雅可比
        dq = torch.matmul(da, k) * s
        dk = torch.matmul(da.transpose(-1, -2), q) * s

        if gqa_rep != 1:
            dk = dk.reshape(B_, Hkv, gqa_rep, Skv, D).sum(dim=2)
            dv = dv.reshape(B_, Hkv, gqa_rep, Skv, D).sum(dim=2)

        dq = dq.to(query.dtype)
        dk = dk.to(key.dtype)
        dv = dv.to(value.dtype)

        d_mask = None
        if (ctx.attn_mask is not None
                and ctx.attn_mask.dtype != torch.bool
                and ctx.attn_mask.requires_grad):
            d_mask = da.sum_to_size(ctx.attn_mask.shape).to(ctx.attn_mask.dtype)

        return dq, dk, dv, d_mask, None, None, None, None, None



def apply(fn, query, key, value, attn_mask=None, dropout_p=0.0,
          is_causal=False, scale=None, enable_gqa=False):
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (query, key, value, attn_mask))
    if needs_grad:
        if dropout_p:
            raise NotImplementedError("Installed SDPA backward requires dropout_p=0")
        return SDPA.apply(query, key, value, attn_mask, dropout_p, is_causal,
                          scale, enable_gqa, fn)
    return fn(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)
