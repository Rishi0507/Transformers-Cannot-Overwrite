"""Write sweep v2 tables for paper/ from results/registers_v2. Stdlib only."""
import json
import sys
from collections import defaultdict
from pathlib import Path

NAME = {"none-rope": "plain, RoPE", "none-none": "plain, NoPE", "scalar-none": "scalar gate", "typed-none": "typed gate"}
ORDER = list(NAME)
OTHERS_LABELS = ["0", "1-4", "5-16", "17-64", "65-256", "257-1024", "1025+"]


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    m = sum(xs) / len(xs)
    return m, min(xs), max(xs), len(xs)


def cell(s, spread=True):
    if s is None:
        return "--"
    return f"{s[0]:.3f} ({s[1]:.3f}, {s[2]:.3f})" if spread and s[3] > 1 else f"{s[0]:.3f}"


def table(spec, head, rows):
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", head + r" \\", r"\midrule",
                      *[r + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}"]) + "\n"


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/registers_v2")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "paper")
    groups = defaultdict(list)
    for f in sorted(src.glob("L*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        groups[(c["keys"], f"{c['gate']}-{c['pos']}")].append(r)
    keys = sorted(groups, key=lambda kv: (kv[0], ORDER.index(kv[1])))
    lens = groups[keys[0]][0]["config"]["test_lens"]
    T = str(lens[-1])

    rows = []
    for k, v in keys:
        runs = groups[(k, v)]
        rows.append(f"{k} & {NAME[v]} & {len(runs)} & " + " & ".join(
            cell(stats([r["eval"][str(L)]["acc"] for r in runs])) for L in lens))
    (out / "table_v2_acc.tex").write_text(table(
        "rlr" + "c" * len(lens), "$K$ & head & seeds & " + " & ".join(f"$T={L}$" for L in lens), rows))

    # accuracy by writes to other keys since the read key was last written, longest length
    nb = len(OTHERS_LABELS)
    rows = []
    for k, v in keys:
        runs = groups[(k, v)]
        rows.append(f"{k} & {NAME[v]} & " + " & ".join(
            cell(stats([r["eval"][T]["by_others"][b] for r in runs]), spread=False) for b in range(nb)))
    (out / "table_v2_others.tex").write_text(table(
        "rl" + "c" * nb, "$K$ & head & " + " & ".join(OTHERS_LABELS), rows))

    # kill-matrix selectivity, typed gates only (a scalar gate dims every key alike):
    # per run, median over keys of the best head's self/cross ratio
    rows = []
    for k, v in keys:
        if not v.startswith("typed"):
            continue
        sel = [sorted(r["kill_matrix"]["selectivity"])[k // 2] for r in groups[(k, v)]]
        if sel:
            rows.append(f"{k} & {NAME[v]} & {cell(stats(sel))}")
    if rows:
        (out / "table_v2_selectivity.tex").write_text(table("rlc", "$K$ & head & median selectivity", rows))

    # interference probe at the in-range gap, mean over seeds, plus the depth probe at the largest c
    pf = src / "probes.json"
    if pf.exists():
        runs = json.loads(pf.read_text())["runs"]
        gap = min((n for r in runs.values() for n in r if n.startswith("interference")), key=lambda n: int(n[16:]))
        ms = list(next(iter(runs.values()))[gap])
        cmax = list(next(iter(runs.values()))["depth"])[-1]
        rows = []
        for k, v in keys:
            rs = [r for name, r in runs.items() if name.startswith(f"L1H2_k{k}_{v}_")]
            if rs:
                rows.append(f"{k} & {NAME[v]} & " + " & ".join(
                    cell(stats([r[gap][m] for r in rs]), spread=False) for m in ms)
                    + " & " + cell(stats([r["depth"][cmax] for r in rs]), spread=False))
        (out / "table_v2_probes.tex").write_text(table(
            "rl" + "c" * (len(ms) + 1), "$K$ & head & " + " & ".join(f"$m={m}$" for m in ms) + f" & depth $c={cmax}$", rows))
    print(f"wrote v2 tables from {sum(map(len, groups.values()))} runs in {len(groups)} cells")
