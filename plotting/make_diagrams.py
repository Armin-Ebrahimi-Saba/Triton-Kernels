#!/usr/bin/env python3
"""Redraw the two poster grid diagrams (swizzling, software pipelining) crisply
at high DPI. The originals were low-res raster (≈900px / ≈1100px wide) with no
vector source; this regenerates them vector-clean so text stays sharp at A0.

Colors and layout were extracted from the original PNGs (flat fills survive
low resolution exactly), so the look matches while the resolution is real.

    python plotting/make_diagrams.py          # writes both PNGs to presentation/
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

DPI = 400
INK = "#222222"

# ---------------------------------------------------------------------------
# 1. Swizzling table: 4 rows x 16 cols, cell[r][c] = thread (r XOR c).
#    Color keyed to the thread id, so a swizzle just permutes colors per row.
# ---------------------------------------------------------------------------
SWZ = ["#cc9a92","#f4c1c2","#f9dbc3","#fdeec6","#baccb6","#c0d4d8","#a0b2cd",
       "#c5def0","#c2bbd2","#d6bac5","#ce695a","#ef8e8f","#f9bf91","#f4d78e",
       "#a1c799","#90b9be"]

def draw_swizzle(out="presentation/swizzling.png"):
    nr, nc = 4, 16
    fig, ax = plt.subplots(figsize=(9.0, 2.0))
    pad = 0.06                                   # white gap between rounded cells
    for r in range(nr):
        for c in range(nc):
            v = r ^ c
            y = nr - 1 - r                        # row 0 at top
            box = FancyBboxPatch((c + pad, y + pad), 1 - 2*pad, 1 - 2*pad,
                                 boxstyle="round,pad=0,rounding_size=0.12",
                                 linewidth=0, facecolor=SWZ[v])
            ax.add_patch(box)
            ax.text(c + 0.5, y + 0.5, f"T{v}", ha="center", va="center",
                    fontsize=11, color=INK)
    ax.set_xlim(0, nc); ax.set_ylim(0, nr)
    ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print(f"wrote {out}")

# ---------------------------------------------------------------------------
# 2. Software-pipeline schedule: 16 cols x 3 rows (Load A / Load B / MMA).
#    Color keyed to tile index t (0 green, 1 purple, 2 blue). Blank = white.
#    Layout (filled columns per group) extracted from the original PNG.
# ---------------------------------------------------------------------------
TILE = ["#68b9a8", "#a680b5", "#66aedb"]         # tile 0 / 1 / 2

# per row: list of (col, label, tile) filled cells; everything else blank.
def _loadrow(letter):
    # green cols 0-3, purple 4,5,7,8, blue 9,10,12,13  (j = 0..3 in order)
    cols = {0:(0,0),1:(1,0),2:(2,0),3:(3,0),
            4:(0,1),5:(1,1),7:(2,1),8:(3,1),
            9:(0,2),10:(1,2),12:(2,2),13:(3,2)}
    return [(c, rf"Load {letter}$^{t}_{j}$", t) for c,(j,t) in cols.items()]

MMA_ROW = [(2,r"MMA$^0_0$",0),(3,r"MMA$^0_1$",0),(4,r"MMA$^0_2$",0),(5,r"MMA$^0_3$",0),
           (6,r"Epilogue$^0$",0),
           (7,r"MMA$^1_0$",1),(8,r"MMA$^1_1$",1),(9,r"MMA$^1_2$",1),(10,r"MMA$^1_3$",1),
           (11,r"Epilogue$^1$",1),
           (12,r"MMA$^2_0$",2),(13,r"MMA$^2_1$",2),(14,r"MMA$^2_2$",2),(15,r"MMA$^2_3$",2)]

def draw_pipeline(out="presentation/pipelining.png"):
    nr, nc = 3, 16
    rows = [_loadrow("A"), _loadrow("B"), MMA_ROW]
    # Taller cells (roughly square) so the figure has real height at a FIXED
    # width -- the poster shows it at natural aspect (width=\linewidth, no height
    # stretch). Width per cell (15/16") still comfortably fits the "Load A" text.
    fig, ax = plt.subplots(figsize=(15.0, 3.6))
    for r in range(nr):
        y = nr - 1 - r
        for col in range(nc):                     # base: white cell + border
            ax.add_patch(Rectangle((col, y), 1, 1, facecolor="white",
                                   edgecolor="#333333", linewidth=0.8))
        for col, label, t in rows[r]:
            ax.add_patch(Rectangle((col, y), 1, 1, facecolor=TILE[t],
                                   edgecolor="#333333", linewidth=0.8))
            ax.text(col + 0.5, y + 0.5, label, ha="center", va="center",
                    fontsize=10, color="black")
    ax.set_xlim(0, nc); ax.set_ylim(0, nr)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print(f"wrote {out}")


if __name__ == "__main__":
    draw_swizzle()
    draw_pipeline()
