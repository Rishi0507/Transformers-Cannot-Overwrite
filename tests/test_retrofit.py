import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from tco.retrofit import add_typed_gates, project_gates  # noqa: E402

T = 20


def tiny(impl):
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128)
    return Qwen3ForCausalLM._from_config(cfg, attn_implementation=impl).eval()


def open_gates(model):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("gate.lam"):
                p.uniform_(0.5, 1.5)


@pytest.mark.parametrize("impl", ["sdpa", "eager"])
def test_patched_model_starts_identical(impl):
    base = tiny(impl)
    model = copy.deepcopy(base)
    add_typed_gates(model, rank=7)
    ids = torch.randint(97, (2, T))
    with torch.no_grad():
        assert torch.allclose(model(ids).logits, base(ids).logits, atol=1e-5)


def test_attention_matches_explicit_penalty():
    model = tiny("eager")
    add_typed_gates(model, rank=5, kill_bias=0.0)
    open_gates(model)
    attn = model.model.layers[0].self_attn
    h = torch.randn(2, T, 64)
    pos = torch.arange(T)[None].expand(2, -1)
    pe = model.model.rotary_emb(h, pos)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    with torch.no_grad():
        got, _ = attn(h, pe, mask)
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        shape = (2, T, -1, 16)
        q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
        v = attn.v_proj(h).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *pe)
        b, S = attn.gate(h)  # (B, kv, T, r)
        g = attn.num_key_value_groups
        k, v, b, S = (x.repeat_interleave(g, dim=1) for x in (k, v, b, S))
        pen = torch.einsum("bhir,bhjr->bhij", S, b) - (b * S).sum(-1)[:, :, None, :]
        w = (q @ k.transpose(-1, -2) * attn.scaling - pen + mask).softmax(-1)
        ref = attn.o_proj((w @ v).transpose(1, 2).reshape(2, T, -1))
    assert torch.allclose(got, ref, atol=1e-5)


@pytest.mark.parametrize("impl", ["sdpa", "eager"])
def test_cached_decoding_matches_full_forward(impl):
    model = tiny(impl)
    add_typed_gates(model, rank=7, kill_bias=0.0)
    open_gates(model)
    ids = torch.randint(97, (1, T))
    with torch.no_grad():
        full = model(ids).logits
        cache = DynamicCache()
        steps = [model(ids[:, :12], cache=cache, use_cache=True).logits]
        for t in range(12, T):
            steps.append(model(ids[:, t:t + 1], cache=cache, use_cache=True).logits)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-4)


def test_gate_scale_gets_gradient_at_init_and_stays_nonnegative():
    model = tiny("sdpa").train()
    add_typed_gates(model, rank=7)
    ids = torch.randint(97, (2, T))
    model(ids, labels=ids).loss.backward()
    lams = [p for n, p in model.named_parameters() if n.endswith("gate.lam")]
    assert any(p.grad.abs().sum() > 0 for p in lams)
    with torch.no_grad():
        lams[0].fill_(-1.0)
    project_gates(model)
    assert (lams[0] >= 0).all()


def test_fp32_gates_run_on_half_precision_base():
    model = tiny("sdpa").to(torch.bfloat16).train()
    add_typed_gates(model, rank=7)
    open_gates(model)
    ids = torch.randint(97, (2, T))
    model(ids, labels=ids).loss.backward()
    gate = model.model.layers[0].self_attn.gate
    assert gate.kill.weight.dtype == torch.float32 and gate.kill.weight.grad is not None
