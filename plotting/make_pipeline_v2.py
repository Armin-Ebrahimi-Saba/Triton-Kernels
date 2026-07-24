#!/usr/bin/env python3
"""An alternative, more 'designed' software-pipelining diagram, drawn from
scratch with matplotlib patches (rounded boxes, drop shadows, a time axis, and
curved prefetch arrows that show loads running AHEAD of the compute that uses
them -- the whole point of pipelining).

Writes presentation/pipelining_v2.{png,pdf}; does NOT touch the existing
pipelining.png or the poster.

    python plotting/make_pipeline_v2.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# tile-index colors (match the current figure): 0 green, 1 purple, 2 blue
TILE   = ["#3fae95", "#9466b0", "#3f9fd6"]
TILE_D = ["#2c8a76", "#75509a", "#2f80b4"]     # darker edge per tile
INK    = "#1a1a1a"
MUTED  = "#8a8a8a"

# Three lanes; each entry: (col, sublabel, tile). Same schedule as the grid
# figure, but here the lane says WHAT hardware does it.
LANE_A = {0:(0,0),1:(1,0),2:(2,0),3:(3,0), 4:(0,1),5:(1,1),7:(2,1),8:(3,1),
          9:(0,2),10:(1,2),12:(2,2),13:(3,2)}
LANE_B = LANE_A
LANE_M = [(2,"0",0),(3,"1",0),(4,"2",0),(5,"3",0),(6,"E",0),
          (7,"0",1),(8,"1",1),(9,"2",1),(10,"3",1),(11,"E",1),
          (12,"0",2),(13,"1",2),(14,"2",2),(15,"3",2)]

def _mma_label(lab, t):
    return f"Epi$^{t}$" if lab == "E" else f"M$^{t}_{lab}$"

LANES = [
    ("Load A  ·  cp.async  gmem→smem", [(c, f"A$^{t}_{j}$", t) for c,(j,t) in LANE_A.items()]),
    ("Load B  ·  cp.async  gmem→smem", [(c, f"B$^{t}_{j}$", t) for c,(j,t) in LANE_B.items()]),
    ("MMA  ·  tensor cores",           [(c, _mma_label(lab, t), t) for c,lab,t in LANE_M]),
]

NC = 16
PAD = 0.12                                        # gap between cells


def cell(ax, col, row, label, t):
    x, y = col + PAD, row + PAD
    w, h = 1 - 2*PAD, 1 - 2*PAD
    # drop shadow
    ax.add_patch(FancyBboxPatch((x + 0.05, y - 0.05), w, h,
                 boxstyle="round,pad=0,rounding_size=0.16",
                 linewidth=0, facecolor="#00000018", zorder=2))
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0,rounding_size=0.16",
                 linewidth=1.4, edgecolor=TILE_D[t], facecolor=TILE[t], zorder=3))
    ax.text(col + 0.5, row + 0.5, label, ha="center", va="center",
            fontsize=17, color="white", zorder=4, fontweight="bold")


def main(out="presentation/pipelining_v2"):
    nr = 3
    fig, ax = plt.subplots(figsize=(15, 4.6))

    # blocks only -- no lane labels, bands, arrows, caption, or time axis.
    for r in range(nr):
        y = nr - 1 - r
        for col, label, t in LANES[r][1]:
            cell(ax, col, y, label, t)

    ax.set_xlim(-0.15, NC + 0.15); ax.set_ylim(-0.15, nr + 0.15)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)
        print(f"wrote {out}.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
