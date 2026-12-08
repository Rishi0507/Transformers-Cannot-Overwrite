import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tco.model import RegisterModel
from tco.tasks import make_batch

DEPTH_EDGES = [1, 2, 4, 8, 16, 32, 64]  # buckets: 1, 2, 3-4, 5-8, ..., 65+
AGE_EDGES = [8, 32, 128, 512, 2048]  # buckets: <=8, 9-32, ..., 2049+
OTHERS_EDGES = [0, 4, 16, 64, 256, 1024]  # buckets: 0, 1-4, 5-16, ..., 1025+


def evaluate(model, cfg, T, n_batches, gen):
    model.eval()
    groups = {"by_depth": DEPTH_EDGES, "by_age": AGE_EDGES, "by_others": OTHERS_EDGES}
    hit = {g: torch.zeros(len(e) + 1) for g, e in groups.items()}
    tot = {g: torch.zeros(len(e) + 1) for g, e in groups.items()}
    B = max(1, cfg.eval_tokens // T)  # fixed tokens per batch at every length
    with torch.no_grad():
        for _ in range(n_batches):
            op, key, val, tgt, depth, age, others = make_batch(B, T, cfg.keys, cfg.vals, zipf=cfg.zipf, gen=gen)
            pred = model(op, key, val).argmax(-1)
            m = tgt >= 0
            ok = (pred == tgt)[m].float()
            for g, x in zip(groups, (depth, age, others)):
                idx = torch.bucketize(x[m], torch.tensor(groups[g]))
                hit[g].index_add_(0, idx, ok)
                tot[g].index_add_(0, idx, torch.ones_like(ok))
    model.train()

    def ratio(h, t):
        return [round((a / b).item(), 4) if b > 0 else None for a, b in zip(h, t)]

    out = {"acc": round((hit["by_depth"].sum() / tot["by_depth"].sum()).item(), 4)}
    out.update({g: ratio(hit[g], tot[g]) for g in groups})
    out["reads_by_others"] = tot["by_others"].long().tolist()
    out["reads"] = int(tot["by_depth"].sum().item())
    return out


@torch.no_grad()
def kill_matrix(model, cfg):
    """First-layer M[h, x, y] = mean_v b(write x, v) . mean_v u(write y, v): how much a write to y
    dims older writes to x. Valid for the input layer only."""
    attn = model.blocks[0].attn
    if attn.gate == "none":
        return None
    x, v = torch.meshgrid(torch.arange(cfg.keys), torch.arange(cfg.vals), indexing="ij")
    emb = model.op(torch.zeros_like(x)) + model.key(x) + model.val(v)  # (K, V, D)
    h = model.blocks[0].ln1(emb.flatten(0, 1))[None]
    u = F.softplus(attn.kill(h)).view(cfg.keys, cfg.vals, attn.heads, -1).mean(1)  # (K, H, r)
    if attn.gate == "typed":
        b = F.softplus(attn.sig(h)).view(cfg.keys, cfg.vals, attn.heads, -1).mean(1)
    else:
        b = torch.ones_like(u)
    M = torch.einsum("xhr,yhr->hxy", b, u)
    eye = torch.eye(cfg.keys, dtype=torch.bool)
    diag, off = M[:, eye], M[:, ~eye].view(attn.heads, cfg.keys, -1)
    return {
        "matrix": [[[round(a, 4) for a in row] for row in Mh] for Mh in M.tolist()],
        # per key: best head's ratio of self-kill to mean cross-kill
        "selectivity": [round(a, 3) for a in (diag / off.mean(-1).clamp(min=1e-6)).max(0).values.tolist()],
    }


def run(cfg):
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = RegisterModel(
        cfg.keys, cfg.vals, dim=cfg.dim, layers=cfg.layers, heads=cfg.heads,
        gate=cfg.gate, rank=cfg.rank, pos=cfg.pos,
    )
    print(f"params {sum(p.numel() for p in model.parameters())}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.steps))))
    )
    losses, t0 = [], time.time()
    for step in range(cfg.steps):
        T = int(torch.randint(cfg.train_len // 2, cfg.train_len + 1, (1,), generator=gen))
        op, key, val, tgt, *_ = make_batch(cfg.batch, T, cfg.keys, cfg.vals, zipf=cfg.zipf, gen=gen)
        loss = F.cross_entropy(model(op, key, val).flatten(0, 1), tgt.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == cfg.steps - 1:
            losses.append([step, round(loss.item(), 4)])
            print(f"step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)

    egen = torch.Generator().manual_seed(10_000 + cfg.seed)
    result = {
        "config": vars(cfg),
        "params": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(time.time() - t0, 1),
        "loss": losses,
        "eval": {str(T): evaluate(model, cfg, T, cfg.eval_batches, egen) for T in cfg.test_lens},
        "depth_edges": DEPTH_EDGES,
        "age_edges": AGE_EDGES,
        "others_edges": OTHERS_EDGES,
        "kill_matrix": kill_matrix(model, cfg),
    }
    if cfg.out:
        Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.out).write_text(json.dumps(result, indent=1))
        torch.save(model.state_dict(), Path(cfg.out).with_suffix(".pt"))
    return result


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--gate", default="none", choices=["none", "scalar", "typed"])
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--pos", default="rope", choices=["rope", "none"])
    p.add_argument("--keys", type=int, default=8)
    p.add_argument("--vals", type=int, default=16)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--train-len", type=int, default=128)
    p.add_argument("--test-lens", type=int, nargs="+", default=[128, 256, 512, 1024])
    p.add_argument("--zipf", type=float, default=0.0)
    p.add_argument("--eval-tokens", type=int, default=8192, help="tokens per eval batch")
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    return p


if __name__ == "__main__":
    res = run(parser().parse_args())
    print(json.dumps(res["eval"], indent=1))
