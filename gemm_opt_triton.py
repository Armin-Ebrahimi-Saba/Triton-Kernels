#!/usr/bin/env python3
"""
GEMM optimization ladder in Triton.

This mirrors the optimization progression from
    https://www.kapilsharma.dev/posts/learn-cutlass-the-hard-way/
which optimizes a CUDA matmul step by step (naive -> coalescing -> shared
memory -> tiling -> vectorization -> warp tiling -> fp16 -> tensor cores ->
double buffering -> CUTLASS).

Triton is a *tile-level* language, so some of the article's manual CUDA
optimizations are performed automatically by the compiler (memory coalescing,
shared-memory staging, register tiling, 128-bit vectorized loads). This file
therefore maps each article step onto the knob that actually controls it in
Triton, so every stage is a real, independently runnable experiment whose
performance you can measure yourself:

    stage 1  Naive, uncoalesced      lane vector spans rows (strided loads)
    stage 2  Global mem coalescing   lane vector spans columns (contiguous)
    stage 3  Shared memory + tiling   tl.dot, small 32x32x32 tile
    stage 4  2D block tiling          64x64x32 tile
    stage 5  Vectorized mem access    128x128x32 tile (Triton auto-vectorizes)
    stage 6  Warp tiling              128x128x32, num_warps=8
    stage 7  16-bit + tensor cores    fp16 in / fp32 acc -> HMMA tensor cores
    stage 8  Double buffering         fp16, software pipelining num_stages=4
    stage 9  Swizzling (L2)           fp16, grouped program ordering GROUP_M=8
    stage 10 "CUTLASS" (autotuned)    @triton.autotune over the full config space
    stage 11 cuBLAS baseline          torch.matmul (fp16)

Usage:
    python gemm_opt_triton.py --list            # list stages
    python gemm_opt_triton.py --stage 7         # run one stage
    python gemm_opt_triton.py --all             # run every stage, print a table
    python gemm_opt_triton.py --stage 9 --size 8192
"""

import argparse                 # command-line argument parsing for main()
import glob                     # find the ncu binary by wildcard path
import os                       # paths, env vars, and creating output directories
import shutil                   # shutil.which() to locate ncu on PATH
import subprocess               # run ncu as a child process
import sys                      # sys.executable (this Python) for the ncu child

import torch                    # tensors, CUDA, the cuBLAS baseline (torch.matmul)
import triton                   # the Triton JIT compiler / autotuner / do_bench
import triton.language as tl    # the in-kernel language (tl.load, tl.dot, ...)

# ---------------------------------------------------------------------------
# Stage 1 & 2: naive kernel (a BLOCK-wide lane vector of outputs per program)
# ---------------------------------------------------------------------------
# In CUDA these two steps differ only in how threads map to output elements.
# Uncoalesced (col-major) makes consecutive threads stride across rows; the
# coalesced (row-major) map makes consecutive threads hit consecutive columns
# so the hardware fuses their loads into one transaction.


@triton.jit                                                                      # compile this function to a GPU kernel
def naive_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                 BLOCK: tl.constexpr, COALESCED: tl.constexpr):
    """Stages 1-2: each program computes a length-BLOCK vector of outputs with a
    scalar K loop. The `COALESCED` flag decides which axis the lane vector runs
    along -- this is what actually makes coalescing visible in Triton.

    Coalescing is an *intra-warp* effect: it depends on whether the lanes of a
    warp address consecutive (contiguous) or strided memory. A scalar
    one-element-per-program kernel has no per-lane address vector, so permuting
    the program->element map does nothing. Here instead each program owns a
    BLOCK-wide vector of lanes:

      * COALESCED (stage 2): the lanes span BLOCK consecutive *columns* of one
        row. The B load `B[k, offs_n]` and the C store are contiguous across
        lanes -> the hardware fuses them into one transaction (coalesced).
      * uncoalesced (stage 1): the lanes span BLOCK consecutive *rows* of one
        column. The A load `A[offs_m, k]` and the C store stride by a full row
        (stride_am / stride_cm) across lanes -> one transaction per lane
        (uncoalesced). Same arithmetic, same output; only the access pattern
        differs.

    Args:
        A, B, C: base GPU pointers to the M x K, K x N, and M x N matrices.
        M, N, K: matrix dimensions (runtime ints).
        stride_am, stride_ak: element strides to move one step along A's M / K axes.
        stride_bk, stride_bn: element strides for B's K / N axes.
        stride_cm, stride_cn: element strides for C's M / N axes.
        BLOCK (constexpr int): number of output elements (lanes) per program.
        COALESCED (constexpr bool): True -> lanes span columns (coalesced loads/
            store); False -> lanes span rows (strided, uncoalesced). This is the
            only difference between stages 1 & 2.
    """
    pid = tl.program_id(0)               # this program's flat index in the 1-D grid
    lane = tl.arange(0, BLOCK)           # the BLOCK lanes this program owns
    if COALESCED:                        # compile-time branch: pick the vector axis
        n_blocks = tl.cdiv(N, BLOCK)     # number of column-blocks per row
        m = pid // n_blocks              # this program's row (scalar, broadcast to lanes)
        offs_n = (pid % n_blocks) * BLOCK + lane   # BLOCK consecutive columns -> contiguous
        mask = offs_n < N                          # guard the ragged last column-block
        acc = tl.zeros((BLOCK, ), dtype=tl.float32)          # per-lane fp32 accumulator
        for k in range(K):                                   # scalar reduction over K
            a = tl.load(A + m * stride_am + k * stride_ak)   # A[m, k]: scalar, broadcast to all lanes
            b = tl.load(B + k * stride_bk + offs_n * stride_bn, mask=mask, other=0.0)  # B[k, offs_n]: contiguous across lanes -> coalesced
            acc += a * b                                     # multiply-accumulate per lane
        tl.store(C + m * stride_cm + offs_n * stride_cn, acc, mask=mask)  # C[m, offs_n]: contiguous store -> coalesced
    else:
        m_blocks = tl.cdiv(M, BLOCK)     # number of row-blocks per column
        n = pid // m_blocks              # this program's column (scalar, broadcast to lanes)
        offs_m = (pid % m_blocks) * BLOCK + lane   # BLOCK consecutive rows -> strided by a full row
        mask = offs_m < M                          # guard the ragged last row-block
        acc = tl.zeros((BLOCK, ), dtype=tl.float32)          # per-lane fp32 accumulator
        for k in range(K):                                   # scalar reduction over K
            a = tl.load(A + offs_m * stride_am + k * stride_ak, mask=mask, other=0.0)  # A[offs_m, k]: strided across lanes -> uncoalesced
            b = tl.load(B + k * stride_bk + n * stride_bn)   # B[k, n]: scalar, broadcast to all lanes
            acc += a * b                                     # multiply-accumulate per lane
        tl.store(C + offs_m * stride_cm + n * stride_cn, acc, mask=mask)  # C[offs_m, n]: strided store -> uncoalesced


def run_naive(A, B, C, coalesced):
    """Launch `naive_kernel` (one BLOCK-wide vector of outputs per program) and
    return its Triton CompiledKernel handle.

    Args:
        A, B, C: the M x K, K x N, and M x N GPU tensors (strides read off them).
        coalesced: forwarded as the kernel's COALESCED constexpr -> selects whether
            the lane vector runs along columns (coalesced) or rows (uncoalesced).
    """
    M, K = A.shape                                       # A is M x K
    N = B.shape[1]                                       # B is K x N -> N columns
    BLOCK = 64                                           # lanes (output elements) per program
    if coalesced:                                        # lanes span columns -> split each row into column-blocks
        grid = (M * ((N + BLOCK - 1) // BLOCK), )        # M rows x ceil(N/BLOCK) column-blocks
    else:                                                # lanes span rows -> split each column into row-blocks
        grid = (N * ((M + BLOCK - 1) // BLOCK), )        # N cols x ceil(M/BLOCK) row-blocks
    return naive_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0),
                              C.stride(1), BLOCK=BLOCK, COALESCED=coalesced)   # launch; returns the CompiledKernel


# ---------------------------------------------------------------------------
# Stage 3-9: one parametric tiled kernel
# ---------------------------------------------------------------------------
# A single kernel covers every tiled stage. The differences between stages are
# entirely in the launch parameters (block sizes, num_warps, num_stages,
# GROUP_M, dtype) -- which is exactly the point: in Triton these optimizations
# are knobs, not rewrites.


@triton.jit                                                                      # compile to a GPU kernel
def matmul_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
                  IEEE: tl.constexpr):
    """Stages 3-10: one tiled BLOCK_M x BLOCK_N x BLOCK_K matmul via `tl.dot`.

    Every tiled stage reuses this kernel with different launch parameters -- tile
    sizes, `GROUP_M` (L2-swizzle on/off), `IEEE` (fp32 FMA vs fp16 tensor cores),
    and the `num_warps` / `num_stages` passed at launch. Triton derives the
    shared-memory staging, register tiling, vectorized loads and software
    pipelining from those knobs, so the stages differ only in parameters.

    Args:
        A, B, C: base GPU pointers to the M x K, K x N, and M x N matrices.
        M, N, K: matrix dimensions (runtime ints).
        stride_a*, stride_b*, stride_c*: element strides for A, B and C so any
            (e.g. transposed) layout works; an element is addressed as
            base + row*stride_row + col*stride_col.
        BLOCK_M, BLOCK_N (constexpr): output-tile size each program computes.
        BLOCK_K (constexpr): reduction chunk loaded and multiplied per inner step.
        GROUP_M (constexpr int): L2-swizzle group height; 0 = plain row-major tile
            order, >0 groups tiles so concurrent ones reuse cache (stage 9).
        IEEE (constexpr bool): True forces fp32 FMA (no TF32 tensor cores) for the
            fp32 stages; False uses default tl.dot -> HMMA tensor cores on fp16.

    Note: num_warps and num_stages are Triton launch metaparameters (set in
    run_tiled), not kernel arguments.
    """
    pid = tl.program_id(0)                 # flat program index for this output tile
    num_pid_m = tl.cdiv(M, BLOCK_M)        # number of tiles along M (ceil division)
    num_pid_n = tl.cdiv(N, BLOCK_N)        # number of tiles along N

    if GROUP_M > 0:                        # compile-time branch: swizzled vs plain tile order
        # L2-swizzled ("grouped") ordering: launch tiles in GROUP_M-tall super
        # blocks so that tiles running concurrently reuse the same rows of A and
        # columns of B, maximizing L2 hit rate.
        num_pid_in_group = GROUP_M * num_pid_n            # tiles per GROUP_M-tall super-block
        group_id = pid // num_pid_in_group                # which super-block this tile is in
        first_pid_m = group_id * GROUP_M                  # first M-tile index of that super-block
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)   # clamp for the last (short) group
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)   # M-tile index (swizzled)
        pid_n = (pid % num_pid_in_group) // group_size_m  # N-tile index (swizzled)
    else:
        # plain row-major tile ordering
        pid_m = pid // num_pid_n           # M-tile index
        pid_n = pid % num_pid_n            # N-tile index

    # `% M` / `% N` keep loads in-bounds (wrapping); the store mask fixes the
    # edges. This is the standard Triton way to avoid separate boundary kernels.
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M   # this tile's M row indices
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N   # this tile's N column indices
    offs_k = tl.arange(0, BLOCK_K)                          # the BLOCK_K reduction indices

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak   # BLOCK_M x BLOCK_K pointer grid into A
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn   # BLOCK_K x BLOCK_N pointer grid into B

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)   # fp32 accumulator tile (stays in registers)
    for k in range(0, tl.cdiv(K, BLOCK_K)):               # loop over K in BLOCK_K-sized chunks
        k_remaining = K - k * BLOCK_K                     # K columns left (for the tail mask)
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)   # load A tile (0-pad the K tail)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)   # load B tile (0-pad the K tail)
        if IEEE:                                          # compile-time branch: fp32 precision mode
            # force plain FMA (no TF32 tensor cores) for the fp32 stages, so the
            # tensor-core jump at stage 7 is a real, visible transition.
            acc = tl.dot(a, b, acc, input_precision="ieee")   # acc += a @ b using CUDA-core FMA
        else:
            # fp16 inputs -> HMMA tensor cores automatically.
            acc = tl.dot(a, b, acc)                       # acc += a @ b on the tensor cores
        a_ptrs += BLOCK_K * stride_ak                     # advance A pointers to the next K chunk
        b_ptrs += BLOCK_K * stride_bk                     # advance B pointers to the next K chunk

    c = acc.to(C.dtype.element_ty)                        # cast the fp32 accumulator to C's dtype
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)     # output row indices (un-wrapped, for masking)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)     # output column indices
    c_ptrs = C + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn   # BLOCK_M x BLOCK_N pointer grid into C
    mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)   # keep only in-bounds output elements
    tl.store(c_ptrs, c, mask=mask)                        # write the output tile


def run_tiled(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, IEEE, num_warps, num_stages):
    """Launch `matmul_kernel` with an explicit tile/schedule configuration and
    return its CompiledKernel handle. Used by every non-autotuned tiled stage.

    Args:
        A, B, C: the M x K, K x N, and M x N GPU tensors (strides read off them).
        BLOCK_M, BLOCK_N, BLOCK_K: output-tile and reduction-chunk sizes.
        GROUP_M: L2-swizzle group height (0 disables swizzling).
        IEEE: force fp32 FMA (True) vs allow fp16 tensor cores (False).
        num_warps: warps per program (warp-tiling knob).
        num_stages: software-pipeline depth (double-buffering knob).
    """
    M, K = A.shape                                        # A is M x K
    N = B.shape[1]                                        # B is K x N
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), )   # one program per output tile
    return matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0),
                               C.stride(1), BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=GROUP_M,
                               IEEE=IEEE, num_warps=num_warps, num_stages=num_stages)   # launch; returns CompiledKernel


# ---------------------------------------------------------------------------
# Stage 10: autotuned kernel ("CUTLASS"-like: let the tool pick the schedule)
# ---------------------------------------------------------------------------

# The Cartesian-product config space the autotuner searches over.
_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8}, num_warps=nw, num_stages=ns)
    for bm in (64, 128, 256)              # candidate M tile sizes
    for bn in (64, 128, 256)             # candidate N tile sizes
    for bk in (32, 64)                   # candidate K chunk sizes
    for nw in (4, 8)                     # candidate warp counts
    for ns in (3, 4, 5)                  # candidate pipeline depths
    if bm * bn <= 128 * 256              # keep shared-memory / register pressure sane
]

# Wrap the same matmul_kernel in an autotuner keyed on the problem shape.
autotuned_kernel = triton.autotune(configs=_AUTOTUNE_CONFIGS, key=["M", "N", "K"])(matmul_kernel)


def run_autotuned(A, B, C):
    """Launch the @triton.autotune'd matmul (stage 10): Triton benchmarks the
    config space and picks the best tile/warps/stages schedule per shape.
    Returns the winning CompiledKernel handle.

    Args:
        A, B, C: the M x K, K x N, and M x N GPU tensors. Tile sizes, warps and
            stages are chosen by the autotuner, not passed in here.
    """
    M, K = A.shape                                        # A is M x K
    N = B.shape[1]                                        # B is K x N
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), )   # grid depends on chosen tile
    # GROUP_M is supplied by the autotune configs; passing it here too would
    # conflict, so only IEEE (not an autotuned symbol) is passed at the call.
    return autotuned_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0),
                                  C.stride(1), IEEE=False)   # launch the best config; returns CompiledKernel


# ---------------------------------------------------------------------------
# Stage 11: persistent kernel
# ---------------------------------------------------------------------------
# Instead of one program per output tile, launch exactly NUM_SMS programs (one
# resident per SM) and have each walk many tiles via a grid-stride loop. This
# amortizes launch/scheduling overhead and keeps each program's pipeline warm --
# the CUDA-side analog is stage 12 (k_mma_persistent_tuned).
@triton.jit                                                                      # compile to a GPU kernel
def matmul_kernel_persistent(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                             GROUP_M: tl.constexpr, NUM_SMS: tl.constexpr):
    """Persistent fp16 matmul: NUM_SMS programs, each looping over many tiles.

    Same per-tile body as `matmul_kernel` (swizzled tile order, tl.dot on tensor
    cores), but wrapped in a grid-stride loop so a fixed pool of programs covers
    every output tile instead of launching one short-lived program per tile.

    Args:
        A, B, C, M, N, K, stride_*: as in `matmul_kernel`.
        BLOCK_M, BLOCK_N, BLOCK_K (constexpr): tile / reduction-chunk sizes.
        GROUP_M (constexpr int): L2-swizzle group height (0 = plain order).
        NUM_SMS (constexpr int): number of persistent programs = the grid size,
            so the grid-stride step matches the launch width exactly.
    """
    start_pid = tl.program_id(0)                       # this persistent program's index (0..NUM_SMS-1)
    num_pid_m = tl.cdiv(M, BLOCK_M)                     # tiles along M
    num_pid_n = tl.cdiv(N, BLOCK_N)                     # tiles along N
    num_tiles = num_pid_m * num_pid_n                   # total output tiles to cover
    for tile_id in range(start_pid, num_tiles, NUM_SMS):   # grid-stride loop over tiles
        if GROUP_M > 0:                                # swizzled ("grouped") tile order for L2 reuse
            num_pid_in_group = GROUP_M * num_pid_n     # tiles per GROUP_M-tall super-block
            group_id = tile_id // num_pid_in_group     # which super-block
            first_pid_m = group_id * GROUP_M           # first M-tile of the super-block
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)   # clamp the last (short) group
            pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)   # swizzled M-tile
            pid_n = (tile_id % num_pid_in_group) // group_size_m   # swizzled N-tile
        else:
            pid_m = tile_id // num_pid_n               # plain row-major M-tile
            pid_n = tile_id % num_pid_n                # plain row-major N-tile
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M   # this tile's M rows (wrapped for loads)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N   # this tile's N cols
        offs_k = tl.arange(0, BLOCK_K)                          # BLOCK_K reduction indices
        a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak   # A tile pointer grid
        b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn   # B tile pointer grid
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)   # fp32 accumulator (in registers)
        for k in range(0, tl.cdiv(K, BLOCK_K)):        # reduce over K in BLOCK_K chunks
            k_remaining = K - k * BLOCK_K              # K left, for the tail mask
            a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)   # load A tile (0-pad tail)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)   # load B tile (0-pad tail)
            acc = tl.dot(a, b, acc)                    # acc += a @ b on the tensor cores (fp16)
            a_ptrs += BLOCK_K * stride_ak              # advance A pointers to next K chunk
            b_ptrs += BLOCK_K * stride_bk              # advance B pointers to next K chunk
        c = acc.to(C.dtype.element_ty)                 # cast accumulator to C's dtype
        offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # output row indices (un-wrapped, for masking)
        offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # output col indices
        c_ptrs = C + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn   # C tile pointer grid
        mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)   # in-bounds mask
        tl.store(c_ptrs, c, mask=mask)                 # write this tile's output


# Autotuned persistent kernel: stage 11 is cumulative over stage 10 (autotuning),
# so the persistent kernel searches the SAME config space as the autotuned stage
# -- it is "autotuning + persistence", not a hand-picked fixed config. The grid is
# a fixed pool of NUM_SMS programs (config-independent), so the autotuner can vary
# BLOCK_*/warps/stages freely while the grid-stride loop still covers every tile.
autotuned_persistent_kernel = triton.autotune(configs=_AUTOTUNE_CONFIGS, key=["M", "N", "K"])(matmul_kernel_persistent)


def run_persistent(A, B, C):
    """Launch the @triton.autotune'd persistent matmul (stage 11): the autotuner
    picks the best tile/warps/stages/GROUP_M schedule, and a fixed pool of NUM_SMS
    persistent programs walks every output tile via a grid-stride loop. This is
    stage 10 (autotuning) with persistence stacked on top. Returns the winning
    CompiledKernel handle.

    Args:
        A, B, C: the M x K, K x N, and M x N GPU tensors. Tile sizes, warps,
            stages and GROUP_M are chosen by the autotuner.
    """
    M, K = A.shape                                     # A is M x K
    N = B.shape[1]                                     # B is K x N
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count   # persistent grid width
    # Grid is a fixed pool of NUM_SMS programs regardless of the chosen tile size;
    # the grid-stride loop covers all tiles, and extra programs (if tiles < SMs)
    # simply do zero iterations. GROUP_M comes from the autotune configs.
    return autotuned_persistent_kernel[(num_sms,)](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0),
                                                   B.stride(1), C.stride(0), C.stride(1), NUM_SMS=num_sms)


# ---------------------------------------------------------------------------
# Benchmark harness
# ---------------------------------------------------------------------------

# The naive stages are far slower (~100-1000x); run them at a smaller size so a
# full --all sweep finishes in reasonable time. do_bench is time-bounded so this is
# mostly about not waiting on a single 20s call.
NAIVE_MAX_SIZE = 1024            # cap the square size of the two scalar naive stages


def _check(C, A, B):
    """Return the max *relative* error of C against an fp32 torch.matmul
    reference (~1e-6 for fp32 stages, ~1e-3 for fp16).

    Args:
        C: the kernel output to validate.
        A, B: the operands; the reference is (A.float() @ B.float()).
    """
    ref = (A.float() @ B.float())                        # fp32 ground-truth matmul
    err = (C.float() - ref).abs().max().item()           # largest absolute deviation
    scale = ref.abs().max().item()                       # normalizer (max magnitude in the reference)
    return err / scale if scale > 0 else err             # relative error (guard against all-zero)


def _kstats(compiled):
    """Pull register / shared-memory stats off a Triton CompiledKernel.

    These are the metrics that actually explain each stage: shared memory per
    block jumps when we tile and again when we double-buffer; registers per
    thread climb with tile size and can start spilling. torch.matmul (cuBLAS)
    is not a Triton kernel, so it returns None for these.

    Args:
        compiled: the CompiledKernel handle returned by a kernel launch, or None
            (the cuBLAS stage), in which case every stat comes back as None.
    """
    md = getattr(compiled, "metadata", None)             # KernelMetadata (or None for cuBLAS)
    shared = getattr(md, "shared", None) if md is not None else None   # shared-memory bytes/block
    return dict(
        regs=getattr(compiled, "n_regs", None),          # registers per thread (from ptxas)
        spills=getattr(compiled, "n_spills", None),      # register spills (0 is good)
        smem_kb=(shared / 1024.0) if shared else None,   # shared memory per block in KB
    )


# ---------------------------------------------------------------------------
# Single source of truth: each stage's configuration.
# Both the benchmark harness and the Nsight Compute profiler build their kernel
# launches from this table, so the two paths always profile the same thing.
# ---------------------------------------------------------------------------
STAGE_CONFIGS = {
    # stage 1: lane vector spans rows -> strided A/C access (uncoalesced)
    1:  dict(name="naive-uncoalesced", dtype_label="fp32", article="Naive Implementation",
             kind="naive", coalesced=False),
    # stage 2: same kernel, lane vector spans columns -> contiguous B/C (coalesced)
    2:  dict(name="coalesced", dtype_label="fp32", article="Global Memory Coalescing",
             kind="naive", coalesced=True),
    # stage 3: introduce tl.dot + shared memory with a small 32x32x32 tile
    3:  dict(name="shared-mem-tiling", dtype_label="fp32", article="Shared Memory Caching",
             kind="tiled", bm=32, bn=32, bk=32, group_m=0, ieee=True, num_warps=4, num_stages=2),
    # stage 4: larger 64x64 output tile (2D register tiling)
    4:  dict(name="2d-block-tiling", dtype_label="fp32", article="1D + 2D Block Tiling",
             kind="tiled", bm=64, bn=64, bk=32, group_m=0, ieee=True, num_warps=4, num_stages=2),
    # stage 5: 128x128 tile -> Triton emits vectorized (128-bit) loads
    5:  dict(name="vectorized", dtype_label="fp32", article="Vectorized Memory Access",
             kind="tiled", bm=128, bn=128, bk=32, group_m=0, ieee=True, num_warps=4, num_stages=2),
    # stage 6: same tile, more warps (warp-tiling knob)
    6:  dict(name="warp-tiling", dtype_label="fp32", article="Warp Tiling",
             kind="tiled", bm=128, bn=128, bk=32, group_m=0, ieee=True, num_warps=8, num_stages=2),
    # stage 7: switch to fp16 (ieee=False) -> HMMA tensor cores light up
    7:  dict(name="fp16-tensorcore", dtype_label="fp16", article="16-bit GEMM + WMMA/Tensorcores",
             kind="tiled", bm=128, bn=128, bk=32, group_m=0, ieee=False, num_warps=8, num_stages=2),
    # stage 8: deeper software pipeline (num_stages=4) = double buffering
    8:  dict(name="double-buffering", dtype_label="fp16", article="Double Buffering (pipelining)",
             kind="tiled", bm=128, bn=128, bk=32, group_m=0, ieee=False, num_warps=8, num_stages=4),
    # stage 9: add L2 swizzling (grouped program order, GROUP_M=8)
    9:  dict(name="swizzling-l2", dtype_label="fp16", article="Swizzling (L2 grouped order)",
             kind="tiled", bm=128, bn=128, bk=32, group_m=8, ieee=False, num_warps=8, num_stages=4),
    # stage 10: let the autotuner pick the whole schedule ("CUTLASS"-like)
    10: dict(name="autotuned", dtype_label="fp16", article="CUTLASS (autotuned schedule)",
             kind="autotuned"),
    # stage 11: persistent kernel = stage 10 (autotuned) + persistence (NUM_SMS
    # programs, grid-stride over tiles). Config is chosen by the autotuner.
    11: dict(name="persistent", dtype_label="fp16", article="Autotuned + persistent (grid-stride tiles)",
             kind="persistent"),
    # stage 12: the vendor baseline, torch.matmul (cuBLAS)
    12: dict(name="cublas-torch", dtype_label="fp16", article="cuBLAS baseline",
             kind="cublas"),
}

# Back-compat view used by --list: id -> (name, dtype_label, article, None).
STAGES = {sid: (c["name"], c["dtype_label"], c["article"], None) for sid, c in STAGE_CONFIGS.items()}


def _dtype_of(cfg):
    """torch dtype for a stage config: fp32 for stages 1-6, fp16 for 7-11.

    Args:
        cfg: a STAGE_CONFIGS entry (only its 'dtype_label' is used).
    """
    return torch.float32 if cfg["dtype_label"] == "fp32" else torch.float16   # map label -> torch dtype


def _stage_size(cfg, size):
    """Actual square size for a stage. The naive kernels are far slower (~100-1000x),
    so they are capped at NAIVE_MAX_SIZE; every other stage uses the full `size`.

    Args:
        cfg: a STAGE_CONFIGS entry (only its 'kind' matters here).
        size: the requested square matrix size M=N=K.
    """
    return min(size, NAIVE_MAX_SIZE) if cfg["kind"] == "naive" else size   # cap naive, pass through the rest


def make_launcher(cfg):
    """Return make_fn(A, B, C) that launches this stage's kernel once and
    returns its CompiledKernel handle (or None for cuBLAS).

    Args:
        cfg: a STAGE_CONFIGS entry; its 'kind' selects the launcher and the rest
            of the dict supplies that kernel's parameters.
    """
    kind = cfg["kind"]                                    # which family of launcher to build
    if kind == "naive":                                   # stages 1-2
        return lambda A, B, C: run_naive(A, B, C, cfg["coalesced"])
    if kind == "tiled":                                   # stages 3-9
        return lambda A, B, C: run_tiled(A, B, C, cfg["bm"], cfg["bn"], cfg["bk"], cfg["group_m"], cfg["ieee"],
                                         cfg["num_warps"], cfg["num_stages"])
    if kind == "autotuned":                               # stage 10
        return lambda A, B, C: run_autotuned(A, B, C)
    if kind == "persistent":                              # stage 11 (autotuned + persistent)
        return lambda A, B, C: run_persistent(A, B, C)
    if kind == "cublas":                                  # stage 12

        def _run(A, B, C):                                # closure matching the make_fn(A, B, C) signature
            torch.matmul(A, B, out=C)                     # cuBLAS matmul into the preallocated C
            return None  # not a Triton kernel -> no reg/smem stats

        return _run
    raise ValueError(f"unknown stage kind: {kind}")       # guard against a bad config


def _make_inputs(cfg, size):
    """Allocate the A, B, C operands for a stage on the GPU. Returns
    (A, B, C, N) where N is the actual (possibly naive-capped) square size.

    Args:
        cfg: a STAGE_CONFIGS entry (selects dtype and the naive size cap).
        size: the requested square matrix size M=N=K.
    """
    dtype = _dtype_of(cfg)                                # fp32 or fp16 for this stage
    M = N = K = _stage_size(cfg, size)                    # square problem, capped for naive stages
    A = torch.randn((M, K), device="cuda", dtype=dtype)   # left operand on the GPU
    B = torch.randn((K, N), device="cuda", dtype=dtype)   # right operand on the GPU
    C = torch.empty((M, N), device="cuda", dtype=dtype)   # output buffer (filled by the kernel)
    return A, B, C, M                                     # M == N == K, returned for metric formulas


def run_stage(sid, size):
    """Run one stage end to end and collect every metric.

    Args:
        sid: stage id (1-11), a key into STAGE_CONFIGS.
        size: square matrix size M=N=K (naive stages are capped internally).

    Returns:
        A dict of metrics: tflops, ms, bandwidth_gbs, peak_mb, io_mb, smem_kb,
        regs, spills, rel_err, plus the stage's id/name/dtype/size.
    """
    cfg = STAGE_CONFIGS[sid]                              # this stage's recipe
    make_fn = make_launcher(cfg)                          # closure that launches the stage's kernel

    torch.cuda.empty_cache()                             # release cached blocks for a clean peak-memory read
    torch.cuda.reset_peak_memory_stats()                # zero the peak-allocated counter
    A, B, C, M = _make_inputs(cfg, size)                # allocate operands (M == actual size)

    compiled = make_fn(A, B, C)   # warm up + capture kernel stats
    torch.cuda.synchronize()                            # wait for the warm-up launch to finish
    ms = triton.testing.do_bench(lambda: make_fn(A, B, C))   # time-bounded steady-state latency (ms)

    peak_mb = torch.cuda.max_memory_allocated() / 1e6   # peak GPU memory during the run (MB)
    io_mb = (M * M + M * M + M * M) * A.element_size() / 1e6   # A+B+C operand footprint (MB)
    tflops = 2.0 * M**3 * 1e-12 / (ms * 1e-3)           # throughput: 2*M*N*K flops / time
    # Effective ("application") bandwidth: the minimum operand traffic (read A,
    # read B, write C, each once) divided by time. MB/ms == GB/s. For a tiled
    # GEMM this is the useful DRAM traffic; it approaches HW peak when a stage is
    # memory-bound and is low (not the bottleneck) once a stage is compute-bound.
    bandwidth_gbs = io_mb / ms                           # effective bandwidth (GB/s)
    rel = _check(C, A, B)                                # correctness vs fp32 reference

    row = dict(id=sid, name=cfg["name"], dtype=cfg["dtype_label"], article=cfg["article"], size=M, ms=ms,
               tflops=tflops, bandwidth_gbs=bandwidth_gbs, peak_mb=peak_mb, io_mb=io_mb, rel_err=rel)   # metric row
    row.update(_kstats(compiled))                        # add regs / spills / smem_kb (None for cuBLAS)
    return row                                           # one dict per stage run


# ---------------------------------------------------------------------------
# Nsight Compute (ncu) hardware-counter profiling
# ---------------------------------------------------------------------------
# The metrics above are compile-time (regs/smem) or coarse runtime (time/mem)
# figures. To get *measured* hardware behaviour -- achieved DRAM bandwidth, L2
# hit rate, tensor-core utilization, occupancy -- we profile under Nsight
# Compute. ncu launches this very script in a child process with the hidden
# --_profile_kernel flag, which runs exactly ONE kernel launch wrapped in an
# NVTX range so ncu can isolate it from all the compile/autotune/reference
# launches via --nvtx-include.

NVTX_RANGE = "gemm_profile"     # name of the NVTX range that marks the single profiled launch

# metric -> (ncu counter name, friendly column, format)
# Metric names are chosen to be valid on GB10 (sm_121): it is an integrated
# Grace-Blackwell chip with unified LPDDR5X memory, so it has NO discrete
# `dram__` counters -- we use the top-level memory-pipeline throughput and L2
# (`lts__`) traffic instead. On Blackwell the tensor pipe counter is also
# renamed `..._subpipe_...`. Change these if you run on a different arch.
NCU_METRICS = {
    "duration_us": ("gpu__time_duration.sum", "dur(us)", "{:>10.1f}"),                                       # kernel time
    "mem_pct": ("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", "Mem%", "{:>10.1f}"),   # memory %
    "sm_pct": ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "SM%", "{:>10.1f}"),                      # compute %
    "tc_pct": ("sm__pipe_tensor_subpipe_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed", "TC%", "{:>10.1f}"),  # tensor-core %
    "l2_hit": ("lts__t_sector_hit_rate.pct", "L2hit%", "{:>10.1f}"),                                         # L2 hit rate
    "l2_gb": ("lts__t_bytes.sum", "L2_GB", "{:>10.3f}"),                                                     # L2 traffic
    "occ_pct": ("sm__warps_active.avg.pct_of_peak_sustained_active", "occ%", "{:>10.1f}"),                   # occupancy
}
# Reverse map (ncu counter name -> our short key) for parsing the CSV back.
_NCU_COUNTER_TO_KEY = {v[0]: k for k, v in NCU_METRICS.items()}


def profile_single(sid, size):
    """Body executed UNDER ncu: compile/autotune outside an NVTX range, then do
    exactly one profiled kernel launch inside it.

    Args:
        sid: stage id (1-11) to profile.
        size: square matrix size for the profiled launch.
    """
    cfg = STAGE_CONFIGS[sid]                              # this stage's recipe
    make_fn = make_launcher(cfg)                          # closure that launches the kernel
    A, B, C, _ = _make_inputs(cfg, size)                  # allocate operands

    make_fn(A, B, C)          # compile / autotune (outside the profiled range)
    torch.cuda.synchronize()                              # ensure all warm-up work is done

    torch.cuda.nvtx.range_push(NVTX_RANGE)                # open the NVTX range ncu filters on
    make_fn(A, B, C)          # the single launch ncu will profile
    torch.cuda.synchronize()                              # wait for the profiled launch
    torch.cuda.nvtx.range_pop()                           # close the NVTX range


def _parse_ncu_csv(text):
    """Parse `ncu --csv --page raw` output into {counter_name: float}.

    This ncu version emits a WIDE csv: one header row listing every column
    name, then a units row (e.g. "ns", "byte"), then one values row per
    profiled kernel. We locate the header by the presence of our counter names,
    then return the last row whose values parse as numbers (skipping the units
    row, whose entries are non-numeric).

    Args:
        text: the raw stdout captured from `ncu --csv --page raw`.

    Returns:
        {ncu_counter_name: float} for the profiled kernel, or {} if none parsed.
    """
    import csv                                            # stdlib CSV reader (local import: only needed here)
    import io as _io                                      # wrap the text in a file-like object
    targets = set(v[0] for v in NCU_METRICS.values())     # the ncu counter names we care about
    rows = [r for r in csv.reader(_io.StringIO(text)) if r]   # all non-empty CSV rows
    hi = next((i for i, r in enumerate(rows) if targets & set(r)), None)   # index of the header row
    if hi is None:                                        # our counters never appeared -> nothing to parse
        return {}
    header = rows[hi]                                     # the column-name row
    col = {name: j for j, name in enumerate(header)}      # column name -> index
    result = {}                                           # accumulates the last numeric data row
    for r in rows[hi + 1:]:                               # rows after the header (units row + value rows)
        if len(r) != len(header):                         # skip malformed rows
            continue
        parsed = {}                                       # counters parsed from this row
        numeric = False                                   # did any cell parse as a number?
        for name in targets:                              # for each counter we want
            j = col.get(name)                             # its column index
            if j is None or j >= len(r):                  # missing/short -> skip
                continue
            try:
                parsed[name] = float(r[j].replace(",", "").strip())   # strip thousands separators, parse
                numeric = True                            # this was a value row
            except ValueError:
                pass  # units row entry (e.g. "ns") -> skip this cell
        if numeric:
            result = parsed  # keep the last numeric (values) row
    return result                                        # {counter: value} for the profiled kernel


def find_ncu():
    """Locate the `ncu` binary. PATH is unreliable under sudo (CUDA's bin dir is
    usually not in sudo's secure_path), so fall back to the env var and the
    standard CUDA / Nsight install locations.

    Returns:
        Path to the `ncu` executable, or None if it cannot be found.
    """
    cand = os.environ.get("NCU") or shutil.which("ncu")   # explicit override, else PATH lookup
    if cand:
        return cand                                       # found it directly
    patterns = [                                          # well-known install locations to glob
        "/usr/local/cuda*/bin/ncu",
        "/opt/nvidia/nsight-compute/*/ncu",
        "/usr/local/NVIDIA-Nsight-Compute*/ncu",
    ]
    for pat in patterns:                                  # try each pattern
        hits = sorted(glob.glob(pat))                     # matches, sorted so newest is last
        if hits:
            return hits[-1]  # newest
    return None                                           # not found anywhere


def profile_stage_with_ncu(sid, size, ncu_bin):
    """Drive ncu on one stage; return a metrics dict (or {'error': msg}).

    Args:
        sid: stage id (1-11) to profile.
        size: square matrix size passed to the profiled child process.
        ncu_bin: path to the `ncu` executable (from find_ncu()).

    Returns:
        A dict of hardware-counter metrics, or {..., 'error': msg} on failure
        (e.g. missing GPU-counter permission).
    """
    counters = ",".join(v[0] for v in NCU_METRICS.values())   # comma-separated ncu --metrics list
    cmd = [                                              # the full ncu command line
        ncu_bin,                                         # the ncu executable
        "--nvtx", "--nvtx-include", f"{NVTX_RANGE}/",    # only profile kernels inside our NVTX range
        "--metrics", counters,                           # collect just our counters
        "--csv", "--page", "raw",                        # machine-readable wide CSV
        "--target-processes", "all",                     # follow child processes
        sys.executable, os.path.abspath(__file__),       # re-run THIS script as the target...
        "--_profile_kernel", str(sid), "--size", str(size),   # ...in single-launch profiling mode
    ]
    cfg = STAGE_CONFIGS[sid]                              # this stage's recipe (for labels)
    base = dict(id=sid, name=cfg["name"], dtype=cfg["dtype_label"], size=_stage_size(cfg, size))   # identity fields

    proc = subprocess.run(cmd, capture_output=True, text=True)   # run ncu, capture stdout/stderr
    combined = proc.stdout + "\n" + proc.stderr          # search both streams for known errors
    if "ERR_NVGPUCTRPERM" in combined or "does not have permission" in combined:   # counter permission denied
        return {**base, "error": "permission"}
    raw = _parse_ncu_csv(proc.stdout)                    # parse the counters out of the CSV
    if not raw:                                          # nothing parsed -> surface the last stderr line
        msg = (proc.stderr.strip().splitlines() or ["no metrics parsed"])[-1]
        return {**base, "error": msg[:80]}

    m = {key: raw.get(counter) for counter, key in _NCU_COUNTER_TO_KEY.items()}   # rename counters -> short keys
    if m.get("duration_us") is not None:
        m["duration_us"] = m["duration_us"] / 1e3  # ns -> us
    if m.get("l2_gb") is not None:
        m["l2_gb"] = m["l2_gb"] / 1e9  # bytes -> GB
    # Measured bandwidth = L2 traffic / duration. On GB10 (unified LPDDR5X, no
    # dram__ counters) L2 traffic is the best measured proxy for memory
    # bandwidth: GB / (us * 1e-6) = GB/s.
    if m.get("l2_gb") is not None and m.get("duration_us"):   # both available -> compute bandwidth
        m["bw_gbs"] = m["l2_gb"] / (m["duration_us"] * 1e-6)
    else:
        m["bw_gbs"] = None                               # not enough data
    m.update(base)                                       # attach id/name/dtype/size
    return m                                             # one metrics dict for this stage


# extra derived columns for the ncu table that are not raw NCU_METRICS entries
_NCU_EXTRA_COLS = {"bw_gbs": ("L2BW(GB/s)", "{:>10.1f}")}


def print_ncu_table(rows):
    """Print the Nsight Compute counter rows as an aligned table (duration,
    memory %, L2 bandwidth, SM %, tensor-core %, L2 hit %, L2 traffic,
    occupancy). Rows that carry an 'error' key print a short failure note.

    Args:
        rows: list of metric dicts from profile_stage_with_ncu (one per stage).
    """
    cols = ["duration_us", "mem_pct", "bw_gbs", "sm_pct", "tc_pct", "l2_hit", "l2_gb", "occ_pct"]   # column order
    labels = {**{k: v[1] for k, v in NCU_METRICS.items()}, **{k: v[0] for k, v in _NCU_EXTRA_COLS.items()}}   # headers
    fmts = {**{k: v[2] for k, v in NCU_METRICS.items()}, **{k: v[1] for k, v in _NCU_EXTRA_COLS.items()}}     # formats
    hdr = f"  {'#':>2}  {'stage':<20} {'dt':>4}"          # fixed left-hand header columns
    for c in cols:                                        # append one header per metric column
        hdr += f"  {labels[c]:>10}"
    print(hdr)                                            # print the header row
    print("  " + "-" * (len(hdr) - 2))                   # underline rule
    for r in rows:                                        # one line per stage
        if "error" in r:                                  # profiling failed for this stage
            print(f"  {r['id']:>2}  {r['name']:<20} {r['dtype']:>4}   -- ncu failed: {r['error']}")
            continue
        line = f"  {r['id']:>2}  {r['name']:<20} {r['dtype']:>4}"   # left-hand identity columns
        for c in cols:                                    # append each metric value
            v = r.get(c)
            line += "  " + (fmts[c].format(v) if v is not None else f"{'--':>10}")   # value or '--'
        print(line)                                       # print the stage's row


def _fmt(v, spec, dash="--"):
    """Format `v` with `spec`, or return `dash` when v is None (for the '--'
    cells cuBLAS leaves in the shared-memory / register columns).

    Args:
        v: the value to format, or None.
        spec: a format spec string (e.g. '6.1f', '4d').
        dash: placeholder returned when v is None.
    """
    return format(v, spec) if v is not None else dash    # formatted value, or the dash placeholder


def print_table(rows):
    """Print all collected metrics as one wide table.

    Ratio columns (xNaive, %cuBLAS) are filled only when the relevant reference
    stage is present in `rows` (i.e. in --all mode); a single --stage run shows
    '--' for them.

    Args:
        rows: list of metric dicts from run_stage (one per stage run).
    """
    naive = next((r["tflops"] for r in rows if r["id"] == 1), None)     # stage-1 throughput (speedup base)
    cublas = next((r["tflops"] for r in rows                            # cuBLAS throughput (efficiency base)
                   if STAGE_CONFIGS.get(r["id"], {}).get("kind") == "cublas"), None)

    hdr = (f"  {'#':>2}  {'stage':<20} {'dt':>4}  {'ms':>8}  {'TFLOPS':>8}  {'xNaive':>7}  "
           f"{'%cuBLAS':>7}  {'peakMB':>7}  {'smemKB':>6}  {'regs':>4}  {'spill':>5}  {'rel_err':>8}")   # header
    print(hdr)                                            # print the header row
    print("  " + "-" * (len(hdr) - 2))                   # underline rule
    for r in rows:                                        # one line per stage
        xnaive = f"{r['tflops'] / naive:6.1f}x" if naive else "   --  "        # speedup vs naive (or '--')
        pctcub = f"{100 * r['tflops'] / cublas:6.1f}%" if cublas else "   --  "   # % of cuBLAS (or '--')
        print(f"  {r['id']:>2}  {r['name']:<20} {r['dtype']:>4}  "
              f"{r['ms']:>8.3f}  {r['tflops']:>8.2f}  {xnaive:>7}  {pctcub:>7}  "
              f"{r['peak_mb']:>7.1f}  {_fmt(r['smem_kb'], '6.1f'):>6}  {_fmt(r['regs'], '4d'):>4}  "
              f"{_fmt(r['spills'], '5d'):>5}  {r['rel_err']:>8.1e}")   # print the stage's metric row


def write_csv(rows, path):
    """Write the collected metric rows to a flat CSV, one row per stage run.

    Args:
        rows: list of metric dicts (extra keys are ignored).
        path: output CSV file path.
    """
    import csv                                            # stdlib CSV writer (local import)
    cols = ["id", "name", "dtype", "size", "ms", "tflops", "bandwidth_gbs", "peak_mb", "io_mb", "smem_kb", "regs",
            "spills", "rel_err"]                          # columns to emit (in order)
    with open(path, "w", newline="") as f:                # open the output file
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")   # ignore any extra dict keys
        w.writeheader()                                   # write the header row
        for r in rows:                                    # write one row per stage
            w.writerow(r)
    print(f"\nWrote {len(rows)} rows to {path}")          # confirm to the user


def _now_iso():
    """Current local time as an ISO-8601 string (seconds precision), stamped
    into the JSON results store."""
    import datetime                                       # local import: only used here
    return datetime.datetime.now().isoformat(timespec="seconds")   # e.g. '2026-07-12T18:24:39'


def write_json(rows, path, mode, accumulate=False):
    """Persist a run to a JSON results store so plots can be regenerated later
    without re-measuring.

    With `accumulate=True`, merge into an existing store at `path` instead of
    overwriting it: the union of per-(name, size) rows is kept, and this run wins
    on collisions. This lets repeated `--sweep --out <same file>` runs add freshly
    benchmarked sizes to previously stored ones (delete the file to start fresh).

    Args:
        rows: flat list of per-(stage[,size]) metric dicts.
        path: output JSON file path (parent directories are created).
        mode: label for the run kind ('benchmark', 'sweep', or 'ncu').
        accumulate: if True, union this run's rows into the existing store at
            `path` (new rows override old ones with the same (name, size)).
    """
    import json                                           # stdlib JSON writer (local import)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)   # ensure the parent dir exists
    if accumulate:                                        # merge into an existing store instead of overwriting
        try:                                             # load the previous store if there is one
            with open(path) as f:                        # open the existing results file
                prev = json.load(f).get("runs", [])      # its stored rows (or [] if malformed shape)
        except (FileNotFoundError, json.JSONDecodeError):   # no prior store, or unreadable -> start empty
            prev = []                                     # nothing to merge in
        by_key = {}                                       # (name, size) -> row; later insert wins
        for r in prev + rows:                             # old first, then this run (this run overrides)
            by_key[(r.get("name"), r.get("size"))] = r    # dedupe by (name, size)
        rows = sorted(by_key.values(), key=lambda r: (r.get("size", 0), r.get("id", 0)))   # stable order
    store = dict(                                         # top-level store object
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "unknown",   # which GPU produced this
        timestamp=_now_iso(),                             # when it was produced
        mode=mode,  # "benchmark" | "sweep" | "ncu"
        sizes=sorted({r["size"] for r in rows if "size" in r}),   # the distinct sizes measured
        runs=rows,                                        # the flat list of metric rows
    )
    with open(path, "w") as f:                            # open the output file
        json.dump(store, f, indent=2)                     # pretty-print the JSON
    print(f"\nWrote {len(rows)} rows to {path}  (mode={mode})")   # confirm to the user


def run_sweep(sizes, sids=None):
    """Benchmark every stage across several matrix sizes; return a flat list of
    rows. Naive stages are capped, so each (stage, actual-size) pair is measured
    at most once (deduplicated).

    Args:
        sizes: list of square matrix sizes (M=N=K) to sweep over.
        sids: optional list of stage ids to restrict to (default: all stages).

    Returns:
        A flat list of per-(stage, size) metric dicts (see run_stage).
    """
    stage_ids = sids if sids is not None else list(STAGES)   # which stages to sweep
    rows = []                                            # accumulates every measured row
    seen = set()                                         # (stage, actual-size) pairs already measured
    for size in sizes:                                   # outer loop over requested sizes
        for sid in stage_ids:                            # inner loop over selected stages
            actual = _stage_size(STAGE_CONFIGS[sid], size)   # the size this stage actually runs at
            if (sid, actual) in seen:                    # naive stages repeat at their cap -> skip dups
                continue
            seen.add((sid, actual))                      # mark this pair measured
            print(f"  benchmarking stage {sid:>2} ({STAGE_CONFIGS[sid]['name']}) at N={actual} ...", flush=True)   # progress
            rows.append(run_stage(sid, size))            # measure and store the row
    return rows                                          # the full sweep


def main():
    """CLI entry point. Parses arguments and dispatches to one of the modes:
    `--list`, a single `--stage`, `--all`, `--sweep` (multi-size store), `--ncu`
    (Nsight Compute profiling), or the hidden `--_profile_kernel` child mode that
    ncu launches. Writes CSV/JSON side outputs when `--csv` / `--out` are given."""
    p = argparse.ArgumentParser(description="Triton GEMM optimization ladder: implement and measure each "
                                "optimization step from the 'Learn CUTLASS the Hard Way' article in Triton.")   # parser
    p.add_argument("--stage", type=int, metavar="N", help="run a single stage 1-11 (see --list)")               # one stage
    p.add_argument("--stages", metavar="LIST", help="comma-separated stage ids to run/sweep/profile (e.g. 3,5,9)")  # subset
    p.add_argument("--all", action="store_true", help="run every stage and print the full metrics table")       # all stages
    p.add_argument("--list", action="store_true", help="list the stages and their article mapping, then exit")  # list mode
    p.add_argument("--size", type=int, default=4096, metavar="N",
                   help="square matrix size M=N=K (default 4096); naive stages are capped at %d" % NAIVE_MAX_SIZE)  # size
    p.add_argument("--sweep", action="store_true",
                   help="benchmark every stage across several sizes (see --sizes) and store the results; "
                        "intended for feeding plot_gemm.py")                                                     # sweep mode
    p.add_argument("--sizes", metavar="LIST", default="512,1024,2048,4096",
                   help="comma-separated matrix sizes for --sweep (default 512,1024,2048,4096)")                 # sweep sizes
    p.add_argument("--accumulate", action="store_true",
                   help="for --sweep: merge into the existing --out store (union by stage+size, this run wins) "
                        "instead of overwriting it, so new sizes add to previously stored ones")                 # accumulate
    p.add_argument("--csv", metavar="PATH", help="also write the collected metrics to a CSV file")              # CSV output
    p.add_argument("--out", metavar="PATH",
                   help="write results to a JSON store (reusable by plot_gemm.py). Defaults to "
                        "results/sweep.json for --sweep and results/ncu.json for --ncu when omitted.")           # JSON output
    p.add_argument("--ncu", action="store_true",
                   help="profile the selected stage(s) with Nsight Compute (measured memory bandwidth, L2 hit "
                        "rate, tensor-core utilization, occupancy). Requires the `ncu` binary and GPU "
                        "performance-counter permission.")                                                       # ncu mode
    p.add_argument("--_profile_kernel", type=int, metavar="N", help=argparse.SUPPRESS)  # internal: ncu child
    args = p.parse_args()                                # parse the command line

    # Parse an optional --stages LIST into a validated list of stage ids.
    selected_ids = None                                  # None -> "all stages"
    if args.stages:
        try:
            selected_ids = [int(s) for s in args.stages.split(",") if s.strip()]
        except ValueError:
            raise SystemExit("--stages must be a comma-separated list of integers (e.g. 3,5,9)")
        bad = [s for s in selected_ids if s not in STAGES]
        if bad:
            raise SystemExit(f"--stages: unknown stage id(s) {bad}; valid ids are {list(STAGES)}")

    # Internal mode: this process was launched by ncu to profile one kernel.
    if args._profile_kernel is not None:                 # hidden child-process entry point
        if not torch.cuda.is_available():                # need a GPU to profile
            raise SystemExit("CUDA GPU required.")
        profile_single(args._profile_kernel, args.size)  # do the single NVTX-wrapped launch
        return

    if args.list:                                        # --list: print the stage table and exit
        print("Stages (article step -> Triton knob):")
        for sid, (name, dtype, article, _) in STAGES.items():   # unpack each stage's summary tuple
            print(f"  {sid:>2}  {name:<20} {dtype:>4}  {article}")
        return

    # ncu driver: don't touch the GPU in the parent (ncu owns the child process).
    if args.ncu:                                         # --ncu: profile with Nsight Compute
        if args.stage is not None:                       # profile a single stage
            if args.stage not in STAGES:                 # validate the id
                raise SystemExit(f"stage must be one of {list(STAGES)}")
            sids = [args.stage]
        elif selected_ids is not None:                   # profile a chosen subset
            sids = selected_ids
        elif args.all:                                   # profile every stage
            sids = list(STAGES)
        else:
            raise SystemExit("--ncu requires --stage N, --stages LIST, or --all")   # nothing selected
        ncu_bin = find_ncu()                             # locate the ncu executable
        if ncu_bin is None:                              # ncu not installed / not found
            raise SystemExit("Could not find the `ncu` binary. Install Nsight Compute, or point the NCU "
                             "environment variable at it (e.g. NCU=/usr/local/cuda/bin/ncu).")
        print(f"Nsight Compute profiling  |  ncu={ncu_bin}  |  "
              f"size M=N=K={args.size} (naive capped at {NAIVE_MAX_SIZE})\n")   # banner
        rows = []                                        # accumulates one metrics dict per stage
        for sid in sids:                                 # profile each selected stage
            print(f"  profiling stage {sid} ({STAGE_CONFIGS[sid]['name']}) ...", flush=True)   # progress
            rows.append(profile_stage_with_ncu(sid, args.size, ncu_bin))
        if any(r.get("error") == "permission" for r in rows):   # counter permission was denied somewhere
            print("\nncu could not access GPU performance counters. Re-run with `sudo`, or allow "
                  "non-admin profiling:\n"
                  "  https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm\n")
        print()                                          # spacer
        print_ncu_table(rows)                            # print the hardware-counter table
        write_json(rows, args.out or "results/ncu.json", mode="ncu")   # store for re-plotting
        return

    if not torch.cuda.is_available():                    # all remaining modes need a GPU
        raise SystemExit("CUDA GPU required.")

    # Sweep mode: benchmark all stages across several sizes and store the results.
    if args.sweep:                                       # --sweep: multi-size run
        sizes = [int(s) for s in args.sizes.split(",") if s.strip()]   # parse the --sizes list
        print(f"GPU: {torch.cuda.get_device_name()}  |  sweep sizes={sizes}\n")   # banner
        rows = run_sweep(sizes, selected_ids)            # benchmark every (selected stage, size)
        write_json(rows, args.out or "results/sweep.json", mode="sweep",
                   accumulate=args.accumulate)           # store (merge into existing when --accumulate)
        return

    print(f"GPU: {torch.cuda.get_device_name()}  |  size M=N=K={args.size}\n")   # banner for single/all modes

    if args.stage is not None:                           # --stage N: run one stage
        if args.stage not in STAGES:                     # validate the id
            raise SystemExit(f"stage must be one of {list(STAGES)}")
        rows = [run_stage(args.stage, args.size)]
    elif selected_ids is not None:                       # --stages LIST: run a subset
        rows = [run_stage(sid, args.size) for sid in selected_ids]
    elif args.all:                                       # --all: run every stage
        rows = [run_stage(sid, args.size) for sid in STAGES]
    else:                                                # no mode selected -> show help
        p.print_help()
        return

    print_table(rows)                                    # print the metrics table
    if args.csv:                                         # optionally also write CSV
        write_csv(rows, args.csv)
    if args.out:                                         # optionally also write the JSON store
        write_json(rows, args.out, mode="benchmark")


if __name__ == "__main__":   # run main() only when executed as a script (not on import)
    main()
