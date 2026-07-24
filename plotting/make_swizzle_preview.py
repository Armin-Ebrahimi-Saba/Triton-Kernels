#!/usr/bin/env python3
"""Correct shared-memory bank-id preview for the stage-9 XOR swizzle.

Reimplements Lei Mao's cute_swizzle_preview tool
(github.com/leimao/CUTLASS-Examples .../cute_swizzle_preview) faithfully:

    idx          = layout(i, j)              = i*stride_m + j*stride_n   (elements)
    swizzled_idx = idx ^ shiftr(idx & yyy_msk)                          (CuTe Swizzle<B,M,S>)
    bank         = (swizzled_idx * element_size // 4) % 32

with yyy_msk = ((1<<B)-1) << (M + max(0,S)) and shiftr = >>S (S>=0).  This is
bit-identical to gemm_cuda.cu:swizzle_off()  offset ^ (((offset>>(M+S))&((1<<B)-1))<<M).

The stage-9 kernel's actual swizzles (gemm_cuda.cu:425-426), on half (2-byte)
elements:
    A tile (BM x BK = 256 x 16, row-major):  Swizzle<3,3,3>
    B tile (BK x BN =  16 x 128, row-major): Swizzle<3,3,4>   <- 16-way conflict lives here

We render the B tile (the one with the pathological 16-way conflict): a window of
16 k-rows x 64 half-cols (= exactly one 32-bank cycle) BEFORE swizzle (identity)
and AFTER Swizzle<3,3,4>. Reading a fragment down a column shows the whole point:
before, every k-row lands on the SAME bank (one solid color per column -> 16-way
conflict); after, the swizzle spreads that column across all 32 banks.

    python plotting/make_swizzle_preview.py     # writes presentation/swizzle_preview.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import hsv_to_rgb

DPI = 400
INK = "#1a1a1a"


def bank_ids(nrows, ncols, stride_m, stride_n, elt_bytes, B, M, S):
    """Bank id (0..31) for every (i,j), applying CuTe Swizzle<B,M,S> (S>=0).

    B==0 disables the swizzle (mask is empty), i.e. the plain layout.
    """
    yyy = ((1 << B) - 1) << (M + max(0, S)) if B > 0 else 0
    out = [[0] * ncols for _ in range(nrows)]
    for i in range(nrows):
        for j in range(ncols):
            idx = i * stride_m + j * stride_n            # element offset
            swz = idx ^ ((idx & yyy) >> S)               # shiftr by S (S>=0)
            out[i][j] = (swz * elt_bytes // 4) % 32       # 4-byte banks, 32 of them
    return out


def bank_color(b):
    """32 distinct-ish hues (golden-ratio spaced) so equal banks share a color."""
    h = (b * 0.61803398875) % 1.0
    return hsv_to_rgb((h, 0.42, 0.98))


def draw_grid(ax, banks, title):
    nrows, ncols = len(banks), len(banks[0])
    for i in range(nrows):
        y = nrows - 1 - i                                 # row 0 at the top
        for j in range(ncols):
            b = banks[i][j]
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor=bank_color(b),
                                   edgecolor="#ffffff", linewidth=0.4))
            ax.text(j + 0.5, y + 0.5, str(b), ha="center", va="center",
                    fontsize=4.6, color=INK)
    ax.set_xlim(-0.05, ncols + 0.05)
    ax.set_ylim(-0.05, nrows + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11, color=INK, pad=6)


def side_by_side(out="presentation/swizzle_preview_side.png", ncols=8, nrows=5):
    """Compact preview: a small PORTION of the B tile, no-swizzle vs swizzled,
    placed next to each other (left/right) instead of stacked."""
    stride_m, stride_n, elt = 128, 1, 2                   # half = 2 bytes
    before = bank_ids(nrows, ncols, stride_m, stride_n, elt, 0, 0, 0)     # no swizzle
    after  = bank_ids(nrows, ncols, stride_m, stride_n, elt, 3, 3, 4)     # Swizzle<3,3,4>

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 7.0))
    draw_grid(axes[0], before, "No swizzle (16-way bank conflict)")
    draw_grid(axes[1], after,  "Swizzle<3, 3, 4>")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.12)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {out}")


def main(out="presentation/swizzle_preview.png"):
    # B tile: BK x BN = 16 x 128 half elements, row-major (stride_m = BN = 128).
    # Show one full bank cycle of columns (64 halves = 128 B = 32 banks).
    nrows, ncols = 16, 64
    stride_m, stride_n, elt = 128, 1, 2                   # half = 2 bytes

    before = bank_ids(nrows, ncols, stride_m, stride_n, elt, 0, 0, 0)     # no swizzle
    after  = bank_ids(nrows, ncols, stride_m, stride_n, elt, 3, 3, 4)     # Swizzle<3,3,4>

    fig, axes = plt.subplots(2, 1, figsize=(13.0, 5.6))
    draw_grid(axes[0], before,
              "B tile, no swizzle  —  every k-row lands on the same banks "
              "(read a column → 16-way conflict)")
    draw_grid(axes[1], after,
              "B tile, Swizzle<3,3,4>  —  each k-row XOR-permuted; a column "
              "now spans all 32 banks (conflict-free)")
    fig.text(0.5, 0.005,
             "shared-memory bank id (0–31) per half element  ·  rows = k (0–15),  "
             "cols = n (0–63 of 128)  ·  formula from Lei Mao cute_swizzle_preview",
             ha="center", fontsize=8, color="#6a6a6a")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.06, hspace=0.28)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
    side_by_side()