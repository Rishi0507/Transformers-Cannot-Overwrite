"""Fine-tune Qwen3 on synthetic key-value update streams: LoRA-only or typed gates plus LoRA.

Both methods see the same streams in the same order. Keys and values exclude every PI-LLM word.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from tco.kvdata import format_answer, make_stream, pillm_words, score, vocab_from_tokenizer
from tco.llm import build, chat_ids, trainable_state
from tco.retrofit import project_gates


def sample(rng, tok, vocab, args):
    while True:
        prompt, ans = make_stream(rng, vocab, rng.randint(*args.keys), rng.randint(*args.updates), args.ask)
        p = chat_ids(tok, prompt)
        a = tok(format_answer(ans) + "<|im_end|>", add_special_tokens=False).input_ids
        if len(p) + len(a) <= args.max_len:
            return p, a


@torch.no_grad()
def synth_eval(model, tok, vocab, n_keys, n_updates, n, seed, device):
    rng, accs = random.Random(seed), []
    model.eval()
    for _ in range(n):
        prompt, ans = make_stream(rng, vocab, n_keys, n_updates, 4)
        ids = torch.tensor([chat_ids(tok, prompt)], device=device)
        out = model.generate(input_ids=ids, max_new_tokens=24 * len(ans), do_sample=False)
        accs.append(score(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), ans))
    model.train()
    return sum(accs) / len(accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--method", default="gates", choices=["lora", "gates"])
    ap.add_argument("--pillm", default="data/pillm/core.parquet")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gate-lr", type=float, default=2e-3)
    ap.add_argument("--keys", type=int, nargs=2, default=[4, 24])
    ap.add_argument("--updates", type=int, nargs=2, default=[1, 20])
    ap.add_argument("--ask", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--eval-updates", type=int, nargs="+", default=[5, 20, 60])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bf16 where supported; fp16 with loss scaling on T4 and P100
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    model, tok = build(args.model, args.method, args.rank, args.lora_r, device, dtype, args.seed)
    if device == "cuda":
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    vocab = vocab_from_tokenizer(tok, pillm_words(args.pillm))
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and ".gate." not in n],
               "lr": args.lr}]
    gp = [p for n, p in model.named_parameters() if p.requires_grad and ".gate." in n]
    if gp:
        groups.append({"params": gp, "lr": args.gate_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    base_lrs = [g["lr"] for g in opt.param_groups]
    print(f"device {device} trainable {sum(p.numel() for g in groups for p in g['params'])} vocab {len(vocab)}",
          flush=True)

    rng, log, t0 = random.Random(args.seed), [], time.time()
    model.train()
    for step in range(args.steps):
        frac = min(1.0, (step + 1) / 50) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * frac
        total = 0.0
        for _ in range(args.accum):
            p, a = sample(rng, tok, vocab, args)
            ids = torch.tensor([p + a], device=device)
            labels = torch.tensor([[-100] * len(p) + a], device=device)
            loss = model(input_ids=ids, labels=labels).loss / args.accum
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        project_gates(model)
        if step % 10 == 0 or step == args.steps - 1:
            log.append([step, round(total, 4)])
            print(f"step {step} loss {total:.4f} ({time.time() - t0:.0f}s)", flush=True)

    ev = {str(u): synth_eval(model, tok, vocab, 16, u, args.eval_n, 10_000 + args.seed, device)
          for u in args.eval_updates}
    print("synthetic eval", ev, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trainable_state(model), out.with_suffix(".pt"))
    out.write_text(json.dumps({"config": vars(args), "loss": log, "synthetic_eval": ev,
                               "train_seconds": round(time.time() - t0, 1)}, indent=1))


if __name__ == "__main__":
    main()
