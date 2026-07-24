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
    ap.add_argument("--horizontal", action="store_true",   # rotate to horizontal bars
                    help="draw horizontal bars (stages down the y-axis) instead of vertical")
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

    labels = [f"{i+1}\n{n}" for i, n in enumerate(names)]   # "number + name" tick labels
    x = range(len(names))                              # categorical positions

    if args.horizontal:
        # Horizontal bars: stages run down the y-axis, speedup grows rightward.
        # Easier to read the (now long) list of stage names left-justified.
        fig, ax = plt.subplots(figsize=(9, 8))         # tall single panel
        bars = ax.barh(x, speedup, color=colors, height=0.72, zorder=3)

        ax.set_xscale("log")                           # range spans 1x..~800x
        ax.set_xlim(0.8, max(speedup) * 1.9)           # headroom for end labels
        ax.invert_yaxis()                              # stage 1 at the top

        for rect, s in zip(bars, speedup):             # value label at each bar's end
            ax.text(s * 1.05, rect.get_y() + rect.get_height() / 2,
                    f"{s:.0f}x" if s >= 10 else f"{s:.1f}x",
                    ha="left", va="center", fontsize=9, color=INK)

        ax.set_yticks(list(x))                         # one tick per stage
        ax.set_yticklabels([f"{i+1}  {n}" for i, n in enumerate(names)], fontsize=8.5)
        ax.set_xlabel("Speedup vs naive baseline (xNaive, log scale)", fontsize=10)
        ax.axvline(1.0, color=MUTED, lw=1, ls="--", zorder=2)      # baseline = 1x
        ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)           # recessive x-grid
        key_x, key_y0 = 0.99, 0.97                     # legend top-right (short early bars)
        key_ha = "right"
    else:
        # Vertical bars (default): stages across the x-axis, speedup grows upward.
        fig, ax = plt.subplots(figsize=(11, 6))        # wide single panel
        bars = ax.bar(x, speedup, color=colors, width=0.72, zorder=3)

        ax.set_yscale("log")                           # range spans 1x..~800x
        ax.set_ylim(0.8, max(speedup) * 1.6)           # headroom for labels

        for rect, s in zip(bars, speedup):             # value label atop each bar
            ax.text(rect.get_x() + rect.get_width() / 2, s * 1.05,
                    f"{s:.0f}x" if s >= 10 else f"{s:.1f}x",
                    ha="center", va="bottom", fontsize=9, color=INK)

        ax.set_xticks(list(x))                         # one tick per stage
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
        ax.set_ylabel("Speedup vs naive baseline (xNaive, log scale)", fontsize=10)
        ax.axhline(1.0, color=MUTED, lw=1, ls="--", zorder=2)     # baseline = 1x
        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)          # recessive y-grid
        key_x, key_y0 = 0.01, 0.97                     # legend at the top-left
        key_ha = "left"

    ax.set_title(args.title, fontsize=12, color=INK, pad=12)
    for spine in ("top", "right"):                     # drop chartjunk spines
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=MUTED)                       # muted tick marks / spines
    ax.tick_params(labelcolor=INK)                     # but darker axis-label text

    # Small color key (blue fp32, green fp16, orange cuBLAS, purple Triton).
    key = [("fp32 kernel", BLUE), ("fp16 kernel", GREEN), ("cuBLAS", ORANGE)]
    if show_triton:
        key.append(("Triton (autotuned)", PURPLE))
    for j, (lab, col) in enumerate(key):               # stack the swatches vertically
        ax.text(key_x, key_y0 - 0.05 * j, f"■ {lab}", transform=ax.transAxes,
                color=col, fontsize=9, va="top", ha=key_ha)

    fig.tight_layout()                                 # pack layout
    fig.savefig(args.out, dpi=600, bbox_inches="tight")   # write PNG (print-quality)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
