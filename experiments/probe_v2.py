"""Controlled probes on saved sweep v2 checkpoints, on natural Zipf background streams.

x is always the rarest key, K - 1. A frequent key never sees long ages in training, so probing it
tests age extrapolation, not interference.

interference: write(x), then a gap of A tokens with no write to x, of which exactly m are writes to other keys
              and the rest are reads and fillers in the training ratio; then read(x). A is fixed, m varies.
depth: a P-token prefix holding c writes to x (the last at P - 1), then the same gap with the training
       write rate, then read(x). Position and age are fixed, c varies.
"""
import argparse
import json
from pathlib import Path

import torch

from tco.model import RegisterModel
from tco.tasks import IGNORE, READ, WRITE, make_batch


def no_writes_to(op, key, x, K, gen):
    """Move every write to key x onto another key. Reads of x stay, as in natural streams."""
    other = (x[:, None] + 1 + torch.randint(K - 1, key.shape, generator=gen)) % K
    return torch.where((op == WRITE) & (key == x[:, None]), other, key)


def gap_ops(B, A, m, gen):
    """A gap ops with exactly m writes; the rest reads and fillers in ratio 3:4."""
    rest = torch.where(torch.rand(B, A, generator=gen) < 3 / 7, READ, IGNORE)
    idx = torch.rand(B, A, generator=gen).argsort(1)[:, :m]
    return rest.scatter(1, idx, WRITE)


def probe(model, K, V, zipf, P, A, m=None, c=None, B=64, gen=None):
    T = P + A + 1
    x = torch.full((B,), K - 1)
    op, key, val, *_ = make_batch(B, T, K, V, zipf=zipf, gen=gen)
    if m is None:
        m = round(A * 0.3)  # training write rate
    op[:, P:P + A] = gap_ops(B, A, m, gen)
    val[:, P:P + A] = torch.where(op[:, P:P + A] == READ, V, torch.randint(V, (B, A), generator=gen))
    key = no_writes_to(op, key, x, K, gen)
    c = c or 1
    pos = torch.rand(B, P - 1, generator=gen).argsort(1)[:, :c - 1]  # earlier writes anywhere in the prefix
    rows = torch.arange(B)[:, None]
    op[rows, pos], key[rows, pos] = WRITE, x[:, None]
    op[:, P - 1], key[:, P - 1] = WRITE, x
    val[:, P - 1] = torch.randint(V, (B,), generator=gen)
    val[rows, pos] = torch.randint(V, pos.shape, generator=gen)
    op[:, -1], key[:, -1], val[:, -1] = READ, x, V
    with torch.no_grad():
        pred = model(op, key, val)[:, -1].argmax(-1)
    return (pred == val[:, P - 1]).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/registers_v2")
    # defaults keep the gap-96 and depth probes within the 128-token training length
    ap.add_argument("--prefix", type=int, default=24)
    ap.add_argument("--depth-prefix", type=int, default=80)
    ap.add_argument("--gaps", type=int, nargs="+", default=[96, 1024])
    ap.add_argument("--ms", type=int, nargs="+", default=[0, 8, 16, 32, 64, 96, 256, 512, 1024])
    ap.add_argument("--cs", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--depth-gap", type=int, default=32)
    ap.add_argument("--batches", type=int, default=4)
    args = ap.parse_args()
    pf = Path(args.dir) / "probes.json"
    out = json.loads(pf.read_text())["runs"] if pf.exists() else {}  # keep earlier probes
    for f in sorted(Path(args.dir).glob("L*.json")):
        if f.stem in out or not f.with_suffix(".pt").exists():
            continue
        cfg = json.loads(f.read_text())["config"]
        model = RegisterModel(cfg["keys"], cfg["vals"], dim=cfg["dim"], layers=cfg["layers"], heads=cfg["heads"],
                              gate=cfg["gate"], rank=cfg["rank"], pos=cfg["pos"])
        model.load_state_dict(torch.load(f.with_suffix(".pt")))
        model.eval()
        gen = torch.Generator().manual_seed(123)
        K, V, z = cfg["keys"], cfg["vals"], cfg["zipf"]

        def avg(**kw):
            return round(sum(probe(model, K, V, z, gen=gen, **kw) for _ in range(args.batches)) / args.batches, 4)

        res = {f"interference_gap{A}": {m: avg(P=args.prefix, A=A, m=m) for m in args.ms if m <= A}
               for A in args.gaps}
        res.update({
            "depth": {c: avg(P=args.depth_prefix, A=args.depth_gap, c=c) for c in args.cs if c < args.depth_prefix}})
        out[f.stem] = res
        print(f.stem, json.dumps(res), flush=True)
    cfg_out = {"prefix": args.prefix, "depth_prefix": args.depth_prefix, "gaps": args.gaps, "depth_gap": args.depth_gap, "batches": args.batches}
    pf.write_text(json.dumps({"config": cfg_out, "runs": out}, indent=1))


if __name__ == "__main__":
    main()
