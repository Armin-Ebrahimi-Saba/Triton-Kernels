#!/usr/bin/env python3
"""Compare the Triton and CUDA GEMM ladders BY RUNTIME (wall-clock ms).

Companion to plot_compare.py (which compares throughput). Same technique-matched
pairing, but bars show milliseconds per 4096^3 GEMM -- LOWER IS BETTER.

Only the 4096^3 stages are shown: the two naive stages are benchmarked at 1024^3
(they are O(1) work/thread and far too slow at 4096), so their runtimes are not
comparable to the rest and are omitted to keep the axis honest. A log y-axis
handles the wide 1.4-76 ms range.

    python plotting/plot_runtime_compare.py --triton gemm_metrics.csv \
        --cuda results/cuda_metrics.csv --out charts/triton_vs_cuda_runtime.png
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")                    # headless backend
import matplotlib.pyplot as plt          # noqa: E402

TRITON, CUDA = "#2a78d6", "#eb6834"      # blue = Triton, orange = CUDA
INK, MUTED, GRID, HAIR = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"

# (label, triton stage name, cuda stage name, triton_is_fused)
# Same technique pairing as plot_compare.py, minus the two 1024^3 naive stages.
TECHNIQUES = [
    ("shared-mem\ntiling", "shared-mem-tiling", "smem-tiling",        False),
    ("2D / register\ntiling", "2d-block-tiling", "2d-blocktiling",    False),
    ("vectorized\nloads",  "vectorized",        "vectorized",         False),
    ("warp\ntiling",       "warp-tiling",       "warptiling",         False),
    ("fp16 tensor cores\n(+ shared staging)", "fp16-tensorcore", "wmma-shared", False),
    ("double\nbuffering",  "double-buffering",  "wmma-doublebuf",     False),
    ("software\npipelining", "double-buffering", "mma-pipelined",    True),   # Triton: num_stages == double-buffer
    ("swizzling\n(L2)",    "swizzling-l2",      "mma-swizzled",      False),
    ("persistent",         "persistent",        "mma-persistent-tuned",    False),
    ("autotuned",          "autotuned",         None,                 False),  # Triton-only
    ("cuBLAS",             "cublas-torch",      "cublas",             False),
]


def load(path):
    """metrics CSV -> ({stage name: ms}, size). Keeps only rows at the largest
    size in the file, so the capped 1024^3 naive stages drop out and the chart is
    a like-for-like comparison at the main problem size (whatever --summary-size
    the driver used)."""
    rows = list(csv.DictReader(open(path)))
    big = max(int(float(r["size"])) for r in rows)
    return {r["name"]: float(r["ms"]) for r in rows if int(float(r["size"])) == big}, big


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triton", default="gemm_metrics.csv")
    ap.add_argument("--cuda", default="results/cuda_metrics.csv")
    ap.add_argument("--out", default="charts/triton_vs_cuda_runtime.png")
    args = ap.parse_args()

    t, tsz = load(args.triton)                         # {name: ms} Triton
    c, csz = load(args.cuda)                           # {name: ms} CUDA
    S = max(tsz, csz)                                   # main problem size for labels

    labels = [tech[0] for tech in TECHNIQUES]          # x labels
    x = range(len(TECHNIQUES))
    w = 0.4                                            # bar half-width
    base = 1.0                                         # log-axis floor for bars

    fig, ax = plt.subplots(figsize=(14, 6.4))
    for i, (label, tname, cname, fused) in enumerate(TECHNIQUES):
        tv = t.get(tname)                              # Triton ms (may repeat if fused)
        cv = c.get(cname) if cname else None           # CUDA ms (None if no such stage)
        if tv is not None:                             # Triton bar (left)
            ax.bar(i - w/2, tv - base, w, bottom=base, color=TRITON, zorder=3,
                   hatch="///" if fused else None,
                   edgecolor="white" if fused else "none", linewidth=0)
            ax.text(i - w/2, tv * 1.04, f"{tv:.1f}", ha="center", va="bottom", fontsize=7.5, color=TRITON)
        if cv is not None:                             # CUDA bar (right)
            ax.bar(i + w/2, cv - base, w, bottom=base, color=CUDA, zorder=3)
            ax.text(i + w/2, cv * 1.04, f"{cv:.1f}", ha="center", va="bottom", fontsize=7.5, color=CUDA)

    ax.set_yscale("log")
    ax.set_ylim(base, max(max(t.values()), max(c.values())) * 1.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(f"Runtime per {S}³ GEMM (ms, log scale) — lower is better", fontsize=10)
    ax.set_title(f"Triton vs CUDA GEMM ladders: runtime, matched by optimization technique  (NVIDIA GB10, {S}³)",
                 fontsize=13, color=INK, pad=10)
    ax.grid(axis="y", which="both", color=GRID, lw=0.7, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED)

    from matplotlib.patches import Patch
    handles = [Patch(color=TRITON, label="Triton (compiler + autotune)"),
               Patch(facecolor=TRITON, hatch="///", edgecolor="white", label="Triton — auto-fused into an earlier stage"),
               Patch(color=CUDA, label="CUDA (hand-written)")]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9)

    fig.text(0.5, 0.005,
             "Lower is better. Bars pair the SAME optimization in each ladder; log y-axis. The two naive stages are "
             "omitted (benchmarked at 1024³, not comparable). Hatched Triton bars repeat an earlier stage because Triton's "
             "compiler folds that step in automatically. 'autotuned' has no CUDA counterpart (cuBLAS is the tuned reference).",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
