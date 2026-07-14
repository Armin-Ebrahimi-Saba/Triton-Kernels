#!/usr/bin/env python3
"""Compare each optimization stage with the stage before it, across matrix
sizes, for both the Triton and CUDA GEMM ladders.

The metric is the **marginal speedup** of a stage over its predecessor:

    marginal[i] = TFLOPS[stage i] / TFLOPS[stage i-1]

at a fixed matrix size. It answers "how much did *this one* optimization add?"
(>1 = it helped, <1 = it regressed) and how that changes with problem size.

Both ladders cap the two scalar naive stages at 1024, so sizes 512 & 1024 carry
the full 1->2->...->12 chain while larger sizes start the chain at stage 3 (the
naive->tiled transition would cross matrix sizes, so it is intentionally left
as a gap rather than reported as a misleading ratio).

    python plotting/compare_stages.py \
        --triton results/sweep.json --cuda results/cuda_sweep.csv \
        --out charts/marginal_speedup.png
"""
import argparse
import csv
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")                    # headless backend
import matplotlib.pyplot as plt          # noqa: E402

INK, MUTED, GRID, HAIR = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"


def size_color_map(sizes):
    """Distinct, ordinal (small->large) colors for however many sizes are present.

    Sampled from viridis so the ramp still reads small->large but adjacent sizes
    stay distinguishable even with 6+ sizes -- the old fixed 4-color dict
    collapsed everything past 4096 to a single gray. Range trimmed to 0.10-0.88
    to skip viridis's pale-yellow end (low contrast on white)."""
    ss = sorted(sizes)
    n = max(len(ss) - 1, 1)
    cmap = matplotlib.colormaps["viridis"]
    return {s: cmap(0.10 + 0.78 * (k / n)) for k, s in enumerate(ss)}


def load_triton(path):
    """Triton sweep JSON -> {size: {id: (name, tflops)}}."""
    d = json.load(open(path))                          # {gpu, runs, ...}
    out = defaultdict(dict)                             # size -> id -> (name, tflops)
    for r in d["runs"]:                                # one row per (stage, size)
        out[int(r["size"])][int(r["id"])] = (r["name"], float(r["tflops"]))
    return out


def load_cuda(path):
    """CUDA combined CSV -> {size: {id: (name, tflops)}}, de-duplicating the
    naive rows that repeat at 1024 across several runs (keep the last)."""
    out = defaultdict(dict)                             # size -> id -> (name, tflops)
    for r in csv.DictReader(open(path)):               # combined long CSV
        out[int(r["size"])][int(r["id"])] = (r["name"], float(r["tflops"]))
    return out


def marginals(bysize, size):
    """For one size, return (target_ids, labels, ratios) for every consecutive
    pair of stages present at that size. ratio is None when the predecessor is
    absent (e.g. naive capped away at large sizes)."""
    stages = bysize.get(size, {})                      # id -> (name, tflops)
    ids = sorted(stages)                               # stage ids present here
    target_ids, labels, ratios = [], [], []
    for i in ids:
        if i == min(ids):                              # first present stage: no predecessor
            continue
        prev = i - 1
        target_ids.append(i)                           # the stage being "added"
        labels.append(f"{i}\n{stages[i][0]}")          # label by the target stage's name
        if prev in stages:                             # both present -> real marginal
            ratios.append(stages[i][1] / stages[prev][1])
        else:                                          # predecessor missing (size mismatch) -> gap
            ratios.append(None)
    return target_ids, labels, ratios


def print_table(name, bysize, sizes):
    """Print a marginal-speedup table: rows = transitions, cols = sizes."""
    print(f"\n=== {name}: marginal speedup (stage_i / stage_i-1) ===")
    # Use the largest size's stage set for a complete row of labels.
    ref = max(sizes, key=lambda s: len(bysize.get(s, {})))
    tids, labels, _ = marginals(bysize, ref)
    # Build a lookup of ratios per size keyed by target id.
    per = {s: dict(zip(*(marginals(bysize, s)[0::2]))) for s in sizes}   # size -> {id: ratio}
    header = "  transition            " + "".join(f"{s:>9}" for s in sizes)
    print(header); print("  " + "-" * (len(header) - 2))
    # Also include transitions only present at smaller sizes (e.g. 1->2, 2->3).
    all_ids = sorted({i for s in sizes for i in marginals(bysize, s)[0]})
    name_by_id = {}
    for s in sizes:
        for i, (nm, _) in bysize.get(s, {}).items():
            name_by_id[i] = nm
    for i in all_ids:
        row = f"  {i-1:>2}->{i:<2} {name_by_id.get(i,''):<14}"
        for s in sizes:
            r = per[s].get(i)
            row += f"{('%.2fx'%r) if r is not None else '--':>9}"
        print(row)


def panel(ax, title, bysize, sizes, colors):
    """Draw one ladder's marginal-speedup lines (one per size) on ax."""
    # x positions come from the fullest stage set (largest chain).
    ref = max(sizes, key=lambda s: len(bysize.get(s, {})))
    ref_ids, ref_labels, _ = marginals(bysize, ref)
    xpos = {i: k for k, i in enumerate(ref_ids)}       # target id -> x index
    for s in sizes:                                    # one line per size
        tids, _, ratios = marginals(bysize, s)
        xs = [xpos[i] for i in tids if i in xpos]
        ys = [r if r is not None else float("nan") for i, r in zip(tids, ratios) if i in xpos]
        ax.plot(xs, ys, "-o", color=colors.get(s, "#333"), lw=1.8, ms=5,
                zorder=3, label=f"{s}³")
    ax.axhline(1.0, color=HAIR, lw=1.1, ls="--", zorder=2)   # 1.0 = no change
    ax.text(len(ref_ids) - 0.5, 1.0, " no change", color=MUTED, fontsize=8, va="bottom", ha="right")
    ax.set_yscale("log")
    ax.set_xticks(range(len(ref_ids)))
    ax.set_xticklabels(ref_labels, rotation=40, ha="right", fontsize=7.5)
    ax.set_title(title, fontsize=11, color=INK, pad=8)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triton", default="results/sweep.json")
    ap.add_argument("--cuda", default="results/cuda_sweep.csv")
    ap.add_argument("--out", default="charts/marginal_speedup.png")
    args = ap.parse_args()

    triton = load_triton(args.triton)                  # {size: {id: (name, tflops)}}
    cuda = load_cuda(args.cuda)
    sizes = sorted(set(triton) & set(cuda))            # sizes measured in both

    print_table("TRITON", triton, sizes)               # stdout tables
    print_table("CUDA", cuda, sizes)

    colors = size_color_map(sizes)                     # ordinal, distinguishable for any count
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    panel(axL, "Triton (compiler + autotune)", triton, sizes, colors)
    panel(axR, "CUDA (hand-written)", cuda, sizes, colors)
    axL.set_ylabel("Marginal speedup vs previous stage  (log; 1.0 = no change)", fontsize=10)
    axR.legend(title="matrix size", loc="upper right", frameon=False, fontsize=9, title_fontsize=9)
    fig.suptitle("Per-stage marginal speedup across sizes: each optimization vs the one before  (NVIDIA GB10)",
                 fontsize=13, color=INK, y=1.0)
    fig.text(0.5, 0.005,
             "Above 1.0 = this optimization helped; below = it regressed. Gaps at the naive->tiled "
             "transition (2->3) at 2048/4096 are intentional: naive is capped at 1024, so that ratio "
             "would cross matrix sizes.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
