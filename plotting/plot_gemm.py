#!/usr/bin/env python3
"""
Plot the GEMM optimization-ladder results the way the reference article does
(https://www.kapilsharma.dev/posts/learn-cutlass-the-hard-way/#performance-analysis-2):
per-stage throughput vs the cuBLAS/PyTorch baseline, plus a stage progression,
efficiency, and bandwidth summary.

Measurement is decoupled from plotting: this script only *reads* the JSON
results store written by `gemm_opt_triton.py --sweep --out results/sweep.json`,
so you can re-plot (restyle, add charts) any time without re-running the GPU.

    # 1. measure once (stores results/sweep.json)
    python gemm_opt_triton.py --sweep --sizes 512,1024,2048,4096 --out results/sweep.json
    # 2. plot any time from the stored results
    python plotting/plot_gemm.py --in results/sweep.json --outdir charts

If results/ncu.json exists (from `gemm_opt_triton.py --all --ncu --out results/ncu.json`)
an extra hardware-counter chart is produced too.

Colors follow the data-viz reference palette (CVD-safe blue/orange/aqua).
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")  # file output only, no display needed
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Palette (from the data-viz reference palette; light surface)
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECOND = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"

BLUE = "#2a78d6"    # categorical slot 1 -> the Triton kernel / fp32
ORANGE = "#eb6834"  # categorical slot 8 -> cuBLAS baseline (CVD-safe vs blue)
AQUA = "#1baf7a"    # categorical slot 2 -> fp16 stages

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": SECOND,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": BASE,
})


def _style_axes(ax):
    """Recessive chrome: no top/right spines, hairline y-grid behind the marks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASE)
    ax.spines["bottom"].set_color(BASE)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _bar_labels(ax, bars, fmt="{:.0f}", fontsize=8, color=SECOND):
    for b in bars:
        h = b.get_height()
        if h <= 0 or np.isnan(h):
            continue
        ax.text(b.get_x() + b.get_width() / 2, h, fmt.format(h), ha="center", va="bottom",
                fontsize=fontsize, color=color)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_store(path):
    with open(path) as f:
        store = json.load(f)
    runs = store["runs"]
    # index: by_stage[id] = {size: row};  order stages by id
    by_stage = {}
    names = {}
    dtypes = {}
    for r in runs:
        by_stage.setdefault(r["id"], {})[r["size"]] = r
        names[r["id"]] = r["name"]
        dtypes[r["id"]] = r["dtype"]
    sizes = sorted({r["size"] for r in runs})
    return store, by_stage, names, dtypes, sizes


def baseline_id(names):
    """Stage id of the cuBLAS reference (the vendor baseline to beat).

    Detected from the data rather than hardcoded, so inserting stages (e.g. a
    persistent-kernel stage) doesn't silently break the baseline lookup.
    """
    for i, n in names.items():                       # find the stage named *cublas*
        if "cublas" in n:
            return i
    return max(names)                                # fallback: assume the last stage


def cublas_by_size(by_stage, bid):
    """{size: tflops} for the cuBLAS baseline stage `bid`."""
    return {sz: row["tflops"] for sz, row in by_stage.get(bid, {}).items()}


# ---------------------------------------------------------------------------
# Chart 1: the article's signature -- per-stage throughput vs cuBLAS across sizes
# ---------------------------------------------------------------------------

def plot_per_stage_vs_cublas(by_stage, names, sizes, outpath, gpu):
    bid = baseline_id(names)                              # cuBLAS stage id (the baseline)
    stage_ids = [i for i in sorted(by_stage) if i != bid]  # every stage except the baseline
    ncols = 5
    nrows = int(np.ceil(len(stage_ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.9 * nrows), squeeze=False)
    cub = by_stage.get(bid, {})

    for k, sid in enumerate(stage_ids):
        ax = axes[k // ncols][k % ncols]
        _style_axes(ax)
        stage_sizes = sorted(by_stage[sid])          # sizes this stage actually ran at
        x = np.arange(len(stage_sizes))
        w = 0.4
        kern = [by_stage[sid][s]["tflops"] for s in stage_sizes]
        base = [cub[s]["tflops"] if s in cub else np.nan for s in stage_sizes]
        ax.bar(x - w / 2, kern, w, color=BLUE, label="stage", edgecolor=SURFACE, linewidth=0.5)
        ax.bar(x + w / 2, base, w, color=ORANGE, label="cuBLAS", edgecolor=SURFACE, linewidth=0.5)
        ax.set_title(f"{sid}. {names[sid]}", fontsize=9, color=INK, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in stage_sizes], fontsize=8)
        ax.tick_params(length=0)
        if k % ncols == 0:
            ax.set_ylabel("TFLOPS", fontsize=8)

    # hide any unused panels
    for k in range(len(stage_ids), nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")

    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    fig.legend(handles, ["Triton stage", "cuBLAS (torch.matmul)"], loc="upper right",
               frameon=False, fontsize=9, ncol=2, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"Throughput per optimization stage vs cuBLAS  —  {gpu}", fontsize=13, color=INK,
                 x=0.01, ha="left", weight="bold")
    fig.text(0.01, 0.005, "x-axis: square matrix size (M=N=K).  Each panel = one stage's kernel vs the cuBLAS baseline.",
             fontsize=8, color=MUTED, ha="left")
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  wrote {outpath}")


# ---------------------------------------------------------------------------
# Chart 2: throughput progression across stages at the largest size
# ---------------------------------------------------------------------------

def plot_progression(by_stage, names, dtypes, size, outpath, gpu):
    bid = baseline_id(names)                          # cuBLAS stage id (colored orange)
    stage_ids = sorted(by_stage)
    vals, labels, colors = [], [], []
    for sid in stage_ids:
        row = by_stage[sid].get(size) or by_stage[sid][max(by_stage[sid])]
        vals.append(row["tflops"])
        labels.append(f"{sid}. {names[sid]}")
        colors.append(ORANGE if sid == bid else (BLUE if dtypes[sid] == "fp32" else AQUA))

    fig, ax = plt.subplots(figsize=(11, 5))
    _style_axes(ax)
    x = np.arange(len(stage_ids))
    bars = ax.bar(x, vals, 0.68, color=colors, edgecolor=SURFACE, linewidth=0.6)
    _bar_labels(ax, bars, fmt="{:.0f}")

    cub = by_stage.get(bid, {}).get(size)
    if cub:
        ax.axhline(cub["tflops"], color=ORANGE, linewidth=1.2, linestyle="--", alpha=0.8)
        ax.text(len(x) - 0.5, cub["tflops"], "  cuBLAS", va="center", ha="left", color=ORANGE, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9, color=SECOND)
    ax.tick_params(length=0)
    ax.set_ylabel("TFLOPS", fontsize=10, color=SECOND)
    ax.set_title(f"GEMM optimization ladder — throughput at {size}³  —  {gpu}", fontsize=13, color=INK,
                 loc="left", weight="bold", pad=10)

    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=AQUA),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    ax.legend(handles, ["fp32 stage", "fp16 stage", "cuBLAS baseline"], frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  wrote {outpath}")


# ---------------------------------------------------------------------------
# Chart 3: efficiency (% of cuBLAS) by stage
# ---------------------------------------------------------------------------

def plot_pct_of_cublas(by_stage, names, size, outpath, gpu):
    bid = baseline_id(names)                          # cuBLAS stage id (= 100%)
    cub = by_stage.get(bid, {}).get(size)
    if not cub:
        return
    base = cub["tflops"]
    stage_ids = [i for i in sorted(by_stage) if i != bid]
    vals = [100 * (by_stage[sid].get(size, by_stage[sid][max(by_stage[sid])])["tflops"]) / base for sid in stage_ids]
    labels = [f"{sid}. {names[sid]}" for sid in stage_ids]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    _style_axes(ax)
    x = np.arange(len(stage_ids))
    bars = ax.bar(x, vals, 0.66, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
    _bar_labels(ax, bars, fmt="{:.0f}%")
    ax.axhline(100, color=ORANGE, linewidth=1.2, linestyle="--", alpha=0.8)
    ax.text(len(x) - 0.5, 100, "  cuBLAS = 100%", va="center", ha="left", color=ORANGE, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9, color=SECOND)
    ax.tick_params(length=0)
    ax.set_ylabel("% of cuBLAS throughput", fontsize=10, color=SECOND)
    ax.set_title(f"Efficiency vs cuBLAS at {size}³  —  {gpu}", fontsize=13, color=INK, loc="left",
                 weight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  wrote {outpath}")


# ---------------------------------------------------------------------------
# Chart 4: effective memory bandwidth by stage
# ---------------------------------------------------------------------------

def plot_bandwidth(by_stage, names, dtypes, size, outpath, gpu):
    bid = baseline_id(names)                          # cuBLAS stage id (colored orange)
    stage_ids = sorted(by_stage)
    vals, labels, colors = [], [], []
    for sid in stage_ids:
        row = by_stage[sid].get(size) or by_stage[sid][max(by_stage[sid])]
        vals.append(row.get("bandwidth_gbs", np.nan))
        labels.append(f"{sid}. {names[sid]}")
        colors.append(ORANGE if sid == bid else (BLUE if dtypes[sid] == "fp32" else AQUA))

    fig, ax = plt.subplots(figsize=(11, 4.8))
    _style_axes(ax)
    x = np.arange(len(stage_ids))
    bars = ax.bar(x, vals, 0.68, color=colors, edgecolor=SURFACE, linewidth=0.6)
    _bar_labels(ax, bars, fmt="{:.0f}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9, color=SECOND)
    ax.tick_params(length=0)
    ax.set_ylabel("effective bandwidth (GB/s)", fontsize=10, color=SECOND)
    ax.set_title(f"Effective memory bandwidth at {size}³  —  {gpu}", fontsize=13, color=INK, loc="left",
                 weight="bold", pad=10)
    fig.text(0.01, 0.005, "Effective = minimum operand traffic (read A + read B + write C) / time. "
             "High = memory-bound; low = compute-bound (bandwidth is not the limiter).",
             fontsize=8, color=MUTED, ha="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=AQUA),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    ax.legend(handles, ["fp32 stage", "fp16 stage", "cuBLAS"], frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  wrote {outpath}")


# ---------------------------------------------------------------------------
# Optional chart 5: Nsight Compute hardware counters (if results/ncu.json exists)
# ---------------------------------------------------------------------------

def plot_ncu(ncu_path, outpath):
    with open(ncu_path) as f:
        store = json.load(f)
    runs = [r for r in store["runs"] if "error" not in r and r.get("tc_pct") is not None]
    if not runs:
        return
    runs.sort(key=lambda r: r["id"])
    labels = [f"{r['id']}. {r['name']}" for r in runs]
    x = np.arange(len(runs))
    tc = [r.get("tc_pct") or 0 for r in runs]
    l2 = [r.get("l2_hit") or 0 for r in runs]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    _style_axes(ax)
    w = 0.4
    b1 = ax.bar(x - w / 2, tc, w, color=BLUE, label="Tensor-core active %", edgecolor=SURFACE, linewidth=0.5)
    b2 = ax.bar(x + w / 2, l2, w, color=AQUA, label="L2 hit %", edgecolor=SURFACE, linewidth=0.5)
    _bar_labels(ax, b1, fmt="{:.0f}")
    _bar_labels(ax, b2, fmt="{:.0f}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9, color=SECOND)
    ax.tick_params(length=0)
    ax.set_ylabel("percent", fontsize=10, color=SECOND)
    ax.set_ylim(0, 118)  # headroom so the legend clears the tall left bars
    ax.set_title(f"Nsight Compute counters — {store.get('gpu', '')}", fontsize=13, color=INK, loc="left",
                 weight="bold", pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.02))
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  wrote {outpath}")


def main():
    p = argparse.ArgumentParser(description="Plot GEMM optimization-ladder results from the stored JSON.")
    p.add_argument("--in", dest="inp", default="results/sweep.json", help="results JSON from --sweep")
    p.add_argument("--outdir", default="charts", help="directory to write PNG charts into")
    p.add_argument("--size", type=int, help="matrix size for the summary charts (default: largest in the data)")
    p.add_argument("--ncu", dest="ncu_in", default="results/ncu.json", help="optional Nsight Compute JSON")
    args = p.parse_args()

    if not os.path.exists(args.inp):
        raise SystemExit(f"results file not found: {args.inp}\nRun: python gemm_opt_triton.py --sweep --out {args.inp}")
    os.makedirs(args.outdir, exist_ok=True)

    store, by_stage, names, dtypes, sizes = load_store(args.inp)
    gpu = store.get("gpu", "")
    size = args.size or max(sizes)
    print(f"Plotting from {args.inp}  (gpu={gpu}, sizes={sizes}, summary size={size})")

    plot_per_stage_vs_cublas(by_stage, names, sizes, os.path.join(args.outdir, "per_stage_vs_cublas.png"), gpu)
    plot_progression(by_stage, names, dtypes, size, os.path.join(args.outdir, "throughput_by_stage.png"), gpu)
    plot_pct_of_cublas(by_stage, names, size, os.path.join(args.outdir, "pct_of_cublas.png"), gpu)
    plot_bandwidth(by_stage, names, dtypes, size, os.path.join(args.outdir, "bandwidth_by_stage.png"), gpu)

    if os.path.exists(args.ncu_in):
        plot_ncu(args.ncu_in, os.path.join(args.outdir, "ncu_counters.png"))

    print(f"Done. Charts in {args.outdir}/")


if __name__ == "__main__":
    main()
