"""Score a base or retrofitted Qwen3 on PI-LLM (core split, update sweep). Greedy decoding."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from tco.kvdata import load_pillm, score
from tco.llm import METHODS, build, chat_ids, load_trainable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--method", default="base", choices=METHODS)
    ap.add_argument("--weights", default="", help=".pt file from retrofit_train.py")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--pillm", default="data/pillm/core.parquet")
    ap.add_argument("--max-tokens", type=int, default=16384, help="skip prompts longer than this")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only, for smoke tests")
    ap.add_argument("--per-level", type=int, default=0, help="at most N prompts per update count")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, tok = build(args.model, args.method, args.rank, args.lora_r, device, dtype)
    if args.weights:
        load_trainable(model, args.weights)
    model.eval()
    rows = load_pillm(args.pillm, args.max_tokens)
    if args.per_level:
        seen, keep = defaultdict(int), []
        for r in rows:
            seen[r["n_updates"]] += 1
            if seen[r["n_updates"]] <= args.per_level:
                keep.append(r)
        rows = keep
    rows = rows[:args.limit] if args.limit else rows
    by_u, recs, t0 = defaultdict(list), [], time.time()
    with torch.no_grad():
        for i, r in enumerate(rows):
            ids = torch.tensor([chat_ids(tok, r["prompt"], args.thinking)], device=device)
            out = model.generate(input_ids=ids, max_new_tokens=args.max_new, do_sample=False)
            text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            acc = score(text, r["answer"])
            by_u[r["n_updates"]].append(acc)
            recs.append({"n_updates": r["n_updates"], "n_tokens": r["n_tokens"], "acc": acc, "tail": text[-300:]})
            print(f"{i + 1}/{len(rows)} updates {r['n_updates']} acc {acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
    summary = {str(u): round(sum(a) / len(a), 4) for u, a in sorted(by_u.items())}
    print(json.dumps(summary), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args), "by_updates": summary, "n": len(recs), "records": recs}, indent=1))


if __name__ == "__main__":
    main()
