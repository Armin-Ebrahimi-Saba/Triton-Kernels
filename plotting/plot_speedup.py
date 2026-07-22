#!/usr/bin/env python3
"""Draw a cumulative-speedup chart (xNaive) from a gemm_metrics.csv run.

Speedup is tflops[stage] / tflops[stage 1], i.e. how many times faster each
optimization stage is than the naive uncoalesced baseline. Plotted on a log
y-axis because the range spans ~1x to ~800x.

    python plotting/plot_speedup.py --in gemm_metrics.csv --out charts/speedup_by_stage.png
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")                    # headless backend (no display needed)
import matplotlib.pyplot as plt          # noqa: E402

# CVD-safe palette (from the dataviz reference): blue = fp32 kernels,
# aqua/green = fp16 kernels, orange = the cuBLAS reference bar, purple = Triton.
BLUE, GREEN, ORANGE, PURPLE = "#2a78d6", "#1baf7a", "#eb6834", "#7b3fbf"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def load(path):
    """Read the metrics CSV and return (names, dtypes, tflops) parallel lists."""
    rows = list(csv.DictReader(open(path)))            # one row per stage
    names = [r["name"] for r in rows]                  # stage names
    dtypes = [r["dtype"] for r in rows]                # fp32 / fp16
    tflops = [float(r["tflops"]) for r in rows]        # throughput per stage
    return names, dtypes, tflops


def color_for(name, dtype):
    """Pick a bar color: orange for cuBLAS, green for fp16, blue for fp32."""
    if "cublas" in name:                               # the vendor reference
        return ORANGE
    return GREEN if dtype == "fp16" else BLUE          # fp16 vs fp32 kernels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="gemm_metrics.csv")   # input CSV
    ap.add_argument("--out", default="charts/speedup_by_stage.png")   # output PNG
    ap.add_argument("--title", default="GEMM optimization ladder: cumulative speedup over naive  (NVIDIA GB10, 4096³)")
    ap.add_argument("--triton", default=None,          # optional Triton metrics CSV
                    help="append the Triton 'autotuned' kernel as one extra bar")
    args = ap.parse_args()

    names, dtypes, tflops = load(args.inp)             # load the run
    base = tflops[0]                                    # stage-1 baseline throughput
    speedup = [t / base for t in tflops]               # cumulative xNaive per stage
    colors = [color_for(n, d) for n, d in zip(names, dtypes)]   # per-bar color

    # Optionally splice in the Triton autotuned kernel for a cross-framework
    # comparison. It is expressed in the SAME units as every other bar --
    # throughput speedup over this run's naive baseline (tflops ratio) -- so it
    # sits on the same axis. (Triton's autotuned run is measured at a larger
    # problem size, hence its edge; see caption.)
    show_triton = args.triton is not None
    if show_triton:
        tnames, tdtypes, ttflops = load(args.triton)
        i = tnames.index("autotuned")                  # the Triton autotuned stage
        names.append("triton-autotuned")               # extra category label
        dtypes.append(tdtypes[i])
        speedup.append(ttflops[i] / base)              # same naive baseline
        colors.append(PURPLE)

    fig, ax = plt.subplots(figsize=(11, 6))            # wide single panel
    x = range(len(names))                              # categorical x positions
    bars = ax.bar(x, speedup, color=colors, width=0.72, zorder=3)   # the bars

    ax.set_yscale("log")                               # range spans 1x..~800x
    ax.set_ylim(0.8, max(speedup) * 1.6)               # headroom for labels

    # Direct value labels on top of each bar (no legend lookup needed).
    for rect, s in zip(bars, speedup):                 # annotate every bar
        ax.text(rect.get_x() + rect.get_width() / 2, s * 1.05,   # just above bar
                f"{s:.0f}x" if s >= 10 else f"{s:.1f}x",         # 1 decimal when small
                ha="center", va="bottom", fontsize=9, color=INK)

    ax.set_xticks(list(x))                             # one tick per stage
    ax.set_xticklabels([f"{i+1}\n{n}" for i, n in enumerate(names)],   # number + name
                       rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Speedup vs naive baseline (xNaive, log scale)", fontsize=10)
    ax.set_title(args.title, fontsize=12, color=INK, pad=12)

    ax.axhline(1.0, color=MUTED, lw=1, ls="--", zorder=2)          # baseline = 1x
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)               # recessive y-grid
    for spine in ("top", "right"):                     # drop chartjunk spines
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=MUTED)                       # muted tick ink

    # Small color key (blue fp32, green fp16, orange cuBLAS) as text, no box.
    ax.text(0.01, 0.97, "■ fp32 kernel", transform=ax.transAxes,
            color=BLUE, fontsize=9, va="top")
    ax.text(0.01, 0.92, "■ fp16 kernel", transform=ax.transAxes,
            color=GREEN, fontsize=9, va="top")
    ax.text(0.01, 0.87, "■ cuBLAS", transform=ax.transAxes,
            color=ORANGE, fontsize=9, va="top")
    if show_triton:
        ax.text(0.01, 0.82, "■ Triton (autotuned)", transform=ax.transAxes,
                color=PURPLE, fontsize=9, va="top")

    fig.tight_layout()                                 # pack layout
    fig.savefig(args.out, dpi=150, bbox_inches="tight")   # write PNG
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
