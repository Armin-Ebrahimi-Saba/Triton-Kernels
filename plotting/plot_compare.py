#!/usr/bin/env python3
"""Compare the Triton and CUDA GEMM ladders BY OPTIMIZATION TECHNIQUE.

The two ladders don't line up 1:1 by stage number (CUDA spells out steps that
Triton's compiler fuses, and only Triton has an autotuned stage). This chart
pairs each *technique* with the stage that implements it in each ladder, so the
same optimization is always compared against the same optimization. Bars are
absolute TFLOPS at a fixed size -- an apples-to-apples throughput comparison.

    python plotting/plot_compare.py --triton gemm_metrics.csv --cuda results/cuda_metrics.csv \
        --out charts/triton_vs_cuda_by_technique.png
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")                    # headless backend
import matplotlib.pyplot as plt          # noqa: E402

TRITON, CUDA = "#2a78d6", "#eb6834"      # blue = Triton, orange = CUDA
INK, MUTED, GRID, HAIR = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"

# (label, triton stage name, cuda stage name, triton_is_fused)
# triton_is_fused=True means Triton has no separate stage for this technique --
# its compiler folds it into an earlier stage, so the Triton value repeats that
# stage's number (drawn hatched). None = that ladder has no such stage.
TECHNIQUES = [
    ("naive\nuncoalesced", "naive-uncoalesced", "naive-uncoalesced", False),
    ("coalescing",         "coalesced",         "coalesced",         False),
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
    """metrics CSV -> ({stage name: tflops}, largest size in the file)."""
    rows = list(csv.DictReader(open(path)))
    big = max(int(float(r["size"])) for r in rows)
    return {r["name"]: float(r["tflops"]) for r in rows}, big


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triton", default="gemm_metrics.csv")
    ap.add_argument("--cuda", default="results/cuda_metrics.csv")
    ap.add_argument("--out", default="charts/triton_vs_cuda_by_technique.png")
    args = ap.parse_args()

    t, tsz = load(args.triton)                         # {name: tflops} Triton
    c, csz = load(args.cuda)                           # {name: tflops} CUDA
    S = max(tsz, csz)                                   # main problem size for labels

    labels = [tech[0] for tech in TECHNIQUES]          # x labels
    x = range(len(TECHNIQUES))
    w = 0.4                                             # bar half-width

    fig, ax = plt.subplots(figsize=(15, 6.4))
    for i, (label, tname, cname, fused) in enumerate(TECHNIQUES):
        tv = t.get(tname)                              # Triton value (may repeat if fused)
        cv = c.get(cname) if cname else None           # CUDA value (None if no such stage)
        if tv is not None:                             # Triton bar (left)
            ax.bar(i - w/2, tv, w, color=TRITON, zorder=3,
                   hatch="///" if fused else None,
                   edgecolor="white" if fused else "none", linewidth=0)
            ax.text(i - w/2, tv + 1.2, f"{tv:.0f}", ha="center", va="bottom", fontsize=7.5, color=TRITON)
        if cv is not None:                             # CUDA bar (right)
            ax.bar(i + w/2, cv, w, color=CUDA, zorder=3)
            ax.text(i + w/2, cv + 1.2, f"{cv:.0f}", ha="center", va="bottom", fontsize=7.5, color=CUDA)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(f"Throughput (TFLOPS) at {S}³", fontsize=10)
    ax.set_ylim(0, max(max(t.values()), max(c.values())) * 1.12)
    ax.set_title(f"Triton vs CUDA GEMM ladders, matched by optimization technique  (NVIDIA GB10, {S}³)",
                 fontsize=13, color=INK, pad=10)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED)

    # Legend (manual, no box).
    from matplotlib.patches import Patch
    handles = [Patch(color=TRITON, label="Triton (compiler + autotune)"),
               Patch(facecolor=TRITON, hatch="///", edgecolor="white", label="Triton — auto-fused into an earlier stage"),
               Patch(color=CUDA, label="CUDA (hand-written)")]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)

    fig.text(0.5, 0.005,
             "Bars pair the SAME optimization in each ladder. Hatched Triton bars repeat an earlier stage because "
             "Triton's compiler folds that step in automatically (software pipelining → num_stages, i.e. the "
             "double-buffering stage). 'autotuned' has no CUDA counterpart (cuBLAS is the tuned reference).",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
