"""Sweep v2: Zipf keys, NoPE for gated heads, long test streams. Skips finished runs."""
import argparse
import itertools
from pathlib import Path

from tco.train import parser, run

VARIANTS = ["none:rope", "scalar:none", "typed:none"]  # gate:pos

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/registers_v2")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--keys", type=int, nargs="+", default=[2, 8, 32])
    p.add_argument("--variants", nargs="+", default=VARIANTS)
    p.add_argument("--heads", type=int, default=2)
    sweep, extra = p.parse_known_args()
    defaults = ["--zipf", "1.0", "--steps", "3000", "--test-lens", "128", "1024", "4096",
                "--eval-tokens", "32768", "--eval-batches", "4"]
    for seed, keys, var in itertools.product(sweep.seeds, sweep.keys, sweep.variants):
        gate, pos = var.split(":")
        out = Path(sweep.out_dir) / f"L1H{sweep.heads}_k{keys}_{gate}-{pos}_s{seed}.json"
        if out.exists():
            continue
        args = defaults + ["--gate", gate, "--pos", pos, "--keys", str(keys), "--heads", str(sweep.heads),
                           "--seed", str(seed), "--out", str(out)] + extra
        print("RUN", " ".join(args), flush=True)
        run(parser().parse_args(args))
