"""Build Qwen3 models for the retrofit runs: base, LoRA-only, or typed gates plus LoRA."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from tco.retrofit import add_typed_gates

METHODS = ("base", "lora", "gates")
TOKENIZER = "Qwen/Qwen3-0.6B"


def build(name, method, rank=8, lora_r=16, device="cpu", dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    if name == "tiny":  # random weights for CPU debugging
        tok = AutoTokenizer.from_pretrained(TOKENIZER)
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=32768,
                          tie_word_embeddings=True)
        model = Qwen3ForCausalLM._from_config(cfg, attn_implementation="sdpa", dtype=dtype)
    else:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa")
    model.to(device)
    if method == "base":
        return model.eval(), tok
    if method == "gates":
        add_typed_gates(model, rank=rank)
    from peft import LoraConfig, get_peft_model
    lcfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lcfg)
    for n, p in model.named_parameters():
        if ".gate." in n:
            p.requires_grad_(True)
    return model, tok


def trainable_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, path):
    state = torch.load(path, map_location="cpu")
    missing = set(state) - {n for n, _ in model.named_parameters()}
    assert not missing, f"unknown parameters: {sorted(missing)[:3]}"
    model.load_state_dict(state, strict=False)
    return model


def chat_ids(tok, prompt, thinking=False):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=thinking)
    return tok(text, add_special_tokens=False).input_ids
