#!/usr/bin/env python3
"""Draw an absolute-throughput (TFLOPS) bar chart of every stage from a
gemm_metrics.csv run, with a cuBLAS reference line.

    python plotting/plot_throughput.py --in results/cuda_metrics.csv \
        --out charts/cuda_throughput_by_stage.png \
        --title "CUDA GEMM ladder: throughput by stage (NVIDIA GB10, 4096³)"
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")                    # headless backend (no display needed)
import matplotlib.pyplot as plt          # noqa: E402

# CVD-safe palette: blue = fp32 kernels, green = fp16 kernels, orange = cuBLAS.
BLUE, GREEN, ORANGE = "#2a78d6", "#1baf7a", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def load(path):
    """Read the metrics CSV -> (names, dtypes, tflops) parallel lists."""
    rows = list(csv.DictReader(open(path)))            # one row per stage
    names = [r["name"] for r in rows]                  # stage names
    dtypes = [r["dtype"] for r in rows]                # fp32 / fp16
    tflops = [float(r["tflops"]) for r in rows]        # throughput per stage
    return names, dtypes, tflops


def color_for(name, dtype):
    """Orange for cuBLAS, green for fp16 kernels, blue for fp32 kernels."""
    if "cublas" in name:
        return ORANGE
    return GREEN if dtype == "fp16" else BLUE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/cuda_metrics.csv")   # input CSV
    ap.add_argument("--out", default="charts/cuda_throughput_by_stage.png")   # output PNG
    ap.add_argument("--title", default="CUDA GEMM ladder: throughput by stage  (NVIDIA GB10, 4096³)")
    args = ap.parse_args()

    names, dtypes, tflops = load(args.inp)             # load the run
    colors = [color_for(n, d) for n, d in zip(names, dtypes)]   # per-bar color

    # cuBLAS reference (the last stage if present, else the max) for the guide line.
    cublas = next((t for n, t in zip(names, tflops) if "cublas" in n), max(tflops))

    fig, ax = plt.subplots(figsize=(11, 6))            # wide single panel
    x = range(len(names))                              # categorical x positions
    bars = ax.bar(x, tflops, color=colors, width=0.72, zorder=3)   # the bars

    ax.set_ylim(0, cublas * 1.15)                      # headroom above cuBLAS
    # Direct value labels on top of every bar (small bars stay readable).
    for rect, t in zip(bars, tflops):
        ax.text(rect.get_x() + rect.get_width() / 2, t + cublas * 0.015,
                f"{t:.1f}", ha="center", va="bottom", fontsize=9, color=INK)

    # cuBLAS reference line + label.
    ax.axhline(cublas, color=ORANGE, lw=1.2, ls="--", zorder=2)
    ax.text(len(names) - 0.5, cublas, f"  cuBLAS = {cublas:.0f} TFLOPS",
            color=ORANGE, fontsize=9, va="center", ha="left")

    ax.set_xticks(list(x))                             # one tick per stage
    ax.set_xticklabels([f"{i+1}\n{n}" for i, n in enumerate(names)],
                       rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Throughput (TFLOPS)", fontsize=10)
    ax.set_title(args.title, fontsize=12, color=INK, pad=12)

    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)    # recessive y-grid
    for spine in ("top", "right"):                     # drop chartjunk spines
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=MUTED)                       # muted tick ink

    # Small color key (no box).
    ax.text(0.01, 0.97, "■ fp32 kernel", transform=ax.transAxes, color=BLUE, fontsize=9, va="top")
    ax.text(0.01, 0.92, "■ fp16 kernel", transform=ax.transAxes, color=GREEN, fontsize=9, va="top")
    ax.text(0.01, 0.87, "■ cuBLAS", transform=ax.transAxes, color=ORANGE, fontsize=9, va="top")

    fig.tight_layout()                                 # pack layout
    fig.savefig(args.out, dpi=150, bbox_inches="tight")   # write PNG
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
