"""Typed forget gates retrofitted into a pretrained Qwen3 model.

Per layer and KV head: kill vectors u = softplus(W_u h + c_u) and signatures b = lam * softplus(W_b h + c_b),
with lam >= 0 initialized to 0, so the patched model starts identical to the base model.
The penalty b_j . (S_i - S_j) is folded into augmented queries and keys (Lemma 0), so the
augmented keys go into the normal KV cache and decoding keeps only the running sum S.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3 import modeling_qwen3 as mq


class TypedGate(nn.Module):
    def __init__(self, hidden, kv_heads, rank, kill_bias=-3.0, sig_bias=0.0):
        super().__init__()
        self.kv_heads, self.rank = kv_heads, rank
        self.kill = nn.Linear(hidden, kv_heads * rank)
        self.sig = nn.Linear(hidden, kv_heads * rank)
        for lin, bias in ((self.kill, kill_bias), (self.sig, sig_bias)):
            nn.init.normal_(lin.weight, std=0.02)
            nn.init.constant_(lin.bias, bias)
        self.lam = nn.Parameter(torch.zeros(kv_heads))  # kept >= 0 by project()

    def forward(self, h, S0=None):
        # h: (B, T, hidden) -> b, S: (B, kv_heads, T, rank)
        B, T, _ = h.shape
        h = h.to(self.kill.weight.dtype)  # gates stay fp32 on a half-precision base
        u = F.softplus(self.kill(h).float()).view(B, T, self.kv_heads, -1).transpose(1, 2)
        b = F.softplus(self.sig(h).float()).view(B, T, self.kv_heads, -1).transpose(1, 2)
        b = b * self.lam.view(1, -1, 1, 1)
        S = u.cumsum(2)
        if S0 is not None:
            S = S + S0[:, :, None]
        return b, S

    @torch.no_grad()
    def project(self):
        self.lam.clamp_(min=0)


def _pad8(x):
    pad = -x.shape[-1] % 8
    return F.pad(x, (0, pad)) if pad else x


def gated_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    """Drop-in replacement for Qwen3Attention.forward with a typed gate."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)

    # continue the running sum S across decoding steps
    past = cache.get_seq_length(self.layer_idx) if cache is not None else 0
    S0 = self._S_last if past > 0 else None
    b, S = self.gate(hidden_states, S0)
    if cache is not None:
        self._S_last = S[:, :, -1].detach()
    Sq = S.repeat_interleave(self.num_key_value_groups, dim=1)
    dt = q.dtype
    q = torch.cat([q * self.scaling, -Sq.to(dt), torch.ones_like(Sq[..., :1]).to(dt)], dim=-1)
    k = torch.cat([k, b.to(dt), (b * S).sum(-1, keepdim=True).to(dt)], dim=-1)
    # pad to a multiple of 8 for fused kernels; v gets the same width
    dv = v.shape[-1]
    q, k = _pad8(q), _pad8(k)
    v = F.pad(v, (0, q.shape[-1] - dv))

    if cache is not None:
        k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
    attn = mq.ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, mq.eager_attention_forward)
    out, w = attn(self, q, k, v, attention_mask, dropout=0.0, scaling=1.0, sliding_window=self.sliding_window, **kwargs)
    out = out[..., :dv].reshape(*input_shape, -1).contiguous()
    return self.o_proj(out), w


def add_typed_gates(model, rank=8, **gate_kw):
    """Patch every Qwen3 attention layer in place. Returns the list of new gate modules."""
    cfg = model.config
    gates = []
    for mod in model.modules():
        if isinstance(mod, mq.Qwen3Attention):
            mod.gate = TypedGate(cfg.hidden_size, cfg.num_key_value_heads, rank, **gate_kw).to(
                next(mod.parameters()).device)
            mod._S_last = None
            mod.forward = gated_forward.__get__(mod)
            gates.append(mod.gate)
    return gates


def gate_parameters(model):
    return [p for n, p in model.named_parameters() if ".gate." in n]


def project_gates(model):
    for mod in model.modules():
        if isinstance(mod, TypedGate):
            mod.project()
