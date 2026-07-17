# Triton vs. CUDA — Stage-by-Stage Kernel Comparison Report

**GPU:** NVIDIA GB10 · **Problem:** square GEMM, `M = N = K = 4096` (naive stages capped at 1024) ·
**Sources:** `gemm_opt_triton.py`, `gemm_cuda.cu`, benchmarked via `run_ladders.sh` ·
**Timing data:** `results/sweep.json` (Triton) and `results/cuda_metrics.csv` (CUDA), both at 4096 unless noted.

This report compares the two implementations of the same 12-stage GEMM optimization
ladder — one written in **Triton** (optimizations expressed as compiler knobs) and one in
**hand-written CUDA** — and explains, per stage, *which kernel wins and why*.

> **How to fill in the placeholders.** Every `«ncu: …»` cell is a value you read out of the
> matching Nsight Compute report in `results/ncu/` (`cuda_stageNN.ncu-rep` /
> `triton_stageNN.ncu-rep`, open with `ncu-ui`). The metric named in the placeholder tells
> you which section to look in:
>
> | Placeholder metric | Nsight Compute location |
> |---|---|
> | DRAM throughput % | *GPU Speed Of Light Throughput → Memory [%]* (or `dram__throughput.avg.pct_of_peak_sustained_elapsed`) |
> | SM throughput % | *GPU Speed Of Light Throughput → Compute (SM) [%]* |
> | Tensor pipe % | *Compute Workload Analysis → Pipe Tensor* (`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`) |
> | L2 hit rate % | *Memory Workload Analysis → L2 Hit Rate* |
> | Achieved occupancy % | *Occupancy → Achieved Occupancy* |
> | Top warp-stall reason | *Warp State Statistics* — the largest "Stall …" bar |
> | Global load efficiency / sectors-per-request | *Memory Workload Analysis → L1/TEX* (ideal = 4 sectors/request for fully coalesced 32-bit accesses) |

---

## 0. Executive summary

| # | Technique | Triton TFLOP/s | CUDA TFLOP/s | Winner | One-line reason |
|---|---|---:|---:|---|---|
| 1 | Naive, uncoalesced (1024³) | 0.11 | 0.22 | **CUDA** | One scalar thread per output has less bookkeeping than Triton's lane-vector program. |
| 2 | Coalesced (1024³) | 0.84 | 1.68 | **CUDA** | Same story — coalescing helps both ~8×, CUDA keeps its constant-factor lead. |
| 3 | Shared-memory tiling | 8.07 | 1.75 | **Triton** | `tl.dot` emits a pipelined, vectorized SMEM kernel; the hand-written 32×32 tile kernel is latency-bound. |
| 4 | 2D block/register tiling | 12.61 | 7.00 | **Triton** | Triton already does register tiling; CUDA is still catching up manually. |
| 5 | Vectorized loads | 14.34 | 12.84 | **Triton** (narrowly) | CUDA's hand-written `float4` path nearly closes the gap Triton got for free. |
| 6 | Warp tiling | 11.58 | 14.67 | **CUDA** | Explicit warp sub-tiles help CUDA; forcing `num_warps=8` hurts Triton's schedule at 4096. |
| 7 | fp16 tensor cores | 49.94 | 15.37 | **Triton** | `tl.dot` on fp16 gives pipelined HMMA immediately; naive WMMA + `__syncthreads` is stall-bound. |
| 8 | Double buffering | 37.31 | 40.19 | **CUDA** | CUDA's register-prefetch double buffer is a 2.6× jump; Triton's `num_stages=4` actually regresses vs. its stage 7. |
| 9 | L2 swizzling | 77.00 | 41.44 | **Triton** | Same grouped launch order in both, but it lands on a much stronger Triton baseline. |
| 10 | Autotune / cp.async pipeline | 91.54 | 42.71 | **Triton** | Autotuning searches the config space; the fixed 3-stage cp.async pipeline can't compete. |
| 11 | Persistent kernel | 69.64 | 43.52 | **Triton** (but both regress/plateau) | Persistence adds little at this size on either side; Triton loses its autotuned schedule headroom. |
| 12 | cuBLAS reference | 83.09 | 82.89 | tie | Same vendor library, reached two ways. |

**Overall picture:** hand-written CUDA wins where the technique is genuinely manual and
the kernel is simple (stages 1–2, 6, 8); Triton wins everywhere its compiler quietly
applies *later* ladder stages ahead of schedule (vectorization, software pipelining,
instruction scheduling — stages 3–5, 7, 9–11). Best Triton stage reaches **~110% of
cuBLAS** at 4096 (91.5 vs 82.9 TFLOP/s), while best hand-written CUDA reaches **~53%**.

---

## 1. Naive, uncoalesced — CUDA wins (0.22 vs 0.11 TFLOP/s @ 1024³)

Both kernels compute one output per lane/thread with a scalar `for k` loop, and both
deliberately stride the slow way (consecutive lanes walk *rows*). CUDA is ~2× faster.

**Why CUDA is better here:** the CUDA kernel is the minimal possible program — one
thread, one dot product, three pointers. The Triton "program" carries a whole
`BLOCK`-wide lane vector with masked loads and offset arithmetic, and the compiler can't
vectorize anything because the access pattern is deliberately strided. When both kernels
are equally memory-crippled, the one with less per-iteration overhead wins.

**Why Triton still matters:** identical *conceptual* code — the stage-2 fix is a
one-line change to the offset math in both languages.

| Nsight Compute (stage 1) | Triton | CUDA |
|---|---|---|
| DRAM throughput % | «ncu: dram % — triton_stage01» | «ncu: dram % — cuda_stage01» |
| Global load sectors/request | «ncu: sectors/req — triton_stage01» | «ncu: sectors/req — cuda_stage01» |
| Top warp-stall reason | «ncu: stall — triton_stage01» | «ncu: stall — cuda_stage01» |
| Achieved occupancy % | «ncu: occupancy — triton_stage01» | «ncu: occupancy — cuda_stage01» |

*Expected signature:* both show terrible sectors/request (≫4) and long-scoreboard stalls;
CUDA should show a lower stall count per issued instruction.

---

## 2. Coalesced — CUDA wins (1.68 vs 0.84 TFLOP/s @ 1024³)

One-line change in both: consecutive lanes/threads now span *columns*, so the `B` loads
and `C` stores fuse into single transactions. Both ladders gain ~8×, which confirms the
technique itself is language-independent — the hardware doesn't care who generated the SASS.

**Why CUDA is still 2× ahead:** same constant-factor argument as stage 1. The interesting
result is the *ratio*: Triton got 7.6× from coalescing, CUDA got 7.8× — the optimization
is worth the same in both.

| Nsight Compute (stage 2) | Triton | CUDA |
|---|---|---|
| Global load sectors/request | «ncu: sectors/req — triton_stage02» | «ncu: sectors/req — cuda_stage02» |
| DRAM throughput % | «ncu: dram % — triton_stage02» | «ncu: dram % — cuda_stage02» |
| L2 hit rate % | «ncu: l2 hit — triton_stage02» | «ncu: l2 hit — cuda_stage02» |

*Expected signature:* sectors/request drops to ~4 in both reports vs. stage 1.

---

## 3. Shared-memory tiling — Triton wins big (8.07 vs 1.75 TFLOP/s)

This is the first stage where the two languages diverge philosophically. CUDA hand-writes
a 32×32 SMEM tile with `__syncthreads()` barriers and a scalar inner product per thread.
Triton just writes a tiled `tl.dot` — and the compiler stages tiles through SMEM **and
also** register-tiles, vectorizes the loads, and software-pipelines the loop.

**Why Triton is better:** it isn't running the same algorithm. The CUDA stage-3 kernel is
an honest "SMEM tiling only" kernel — one FMA per thread per k-step, barrier-bound, low
ILP. Triton's stage 3 is effectively CUDA's stages 3+4+5+8 fused, because those are not
optional in the Triton compiler. The 4.6× gap is the price of *not yet* having applied
the rest of the ladder by hand.

**Why the CUDA version is still valuable:** it isolates the technique. You can see in the
ladder that SMEM tiling *alone* buys almost nothing over coalesced (1.68 → 1.75 TFLOP/s
at these sizes) until register tiling gives each thread more work — a lesson Triton hides.

| Nsight Compute (stage 3) | Triton | CUDA |
|---|---|---|
| SM throughput % | «ncu: sm % — triton_stage03» | «ncu: sm % — cuda_stage03» |
| Top warp-stall reason | «ncu: stall — triton_stage03» | «ncu: stall — cuda_stage03» |
| Executed IPC | «ncu: ipc — triton_stage03» | «ncu: ipc — cuda_stage03» |
| SMEM bank conflicts / barrier stalls | «ncu: barrier/bank — triton_stage03» | «ncu: barrier/bank — cuda_stage03» |

*Expected signature:* CUDA dominated by `barrier` / `short scoreboard` stalls and low IPC;
Triton shows much higher IPC and `math`-pipe throughput.

---

## 4. 2D block / register tiling — Triton wins (12.61 vs 7.00 TFLOP/s)

CUDA gets its biggest fp32 jump of the whole ladder here (1.75 → 7.00, exactly the 4×
the article promises): each thread now computes a 4×4 micro-tile from register-cached
operands, quadrupling arithmetic intensity per SMEM access.

**Why Triton still leads:** register tiling was already on in stage 3, so Triton's gain
here is only from a bigger block (64×64), i.e. better SMEM reuse — the CUDA gain is
register reuse *plus* tile size. CUDA is closing the gap fast (from 4.6× behind to 1.8×).

**Why CUDA's version is more instructive:** the register micro-tile is explicit
(`threadResults[TM*TN]`), so the occupancy-vs-registers tradeoff is visible in the
register count and can be tuned deliberately.

| Nsight Compute (stage 4) | Triton | CUDA |
|---|---|---|
| Registers / thread | «ncu: regs — triton_stage04» | «ncu: regs — cuda_stage04» |
| Achieved occupancy % | «ncu: occupancy — triton_stage04» | «ncu: occupancy — cuda_stage04» |
| SM throughput % | «ncu: sm % — triton_stage04» | «ncu: sm % — cuda_stage04» |
| L1/TEX hit rate % | «ncu: l1 hit — triton_stage04» | «ncu: l1 hit — cuda_stage04» |

---

## 5. Vectorized memory access — near-tie, Triton ahead (14.34 vs 12.84 TFLOP/s)

CUDA rewrites its loads as 128-bit `float4` (with a transpose-on-load of the A tile);
Triton just grows the tile to 128×128 because its loads were *already* 128-bit.

**Why this stage is the fairest fight so far:** by stage 5 the CUDA kernel has manually
implemented everything Triton's compiler does for an fp32 tiled kernel, and the gap
shrinks to ~12%. The residual difference is instruction scheduling and pipelining
quality, which Triton's compiler still does and stage-5 CUDA doesn't (that's stage 8's job).

**Watch the register pressure:** the Triton metrics at 16K (`gemm_metrics.csv`) show
stage 5 spilling (255 regs, 44 spill bytes) — Triton's big-tile choice isn't free, and
CUDA's explicit 8×8 micro-tile controls this more precisely.

| Nsight Compute (stage 5) | Triton | CUDA |
|---|---|---|
| % of global loads that are 128-bit (LDG.128) | «ncu: vec loads — triton_stage05» | «ncu: vec loads — cuda_stage05» |
| Registers / thread (+ spills) | «ncu: regs/spills — triton_stage05» | «ncu: regs/spills — cuda_stage05» |
| SM throughput % | «ncu: sm % — triton_stage05» | «ncu: sm % — cuda_stage05» |
| DRAM throughput % | «ncu: dram % — triton_stage05» | «ncu: dram % — cuda_stage05» |

---

## 6. Warp tiling — CUDA wins (14.67 vs 11.58 TFLOP/s)

The one fp32 stage where hand-written CUDA beats Triton outright.

**Why CUDA is better:** warp tiling is a real, manual restructuring in CUDA — each warp
owns a sub-tile, which shortens the SMEM→register data paths, removes inter-warp
scheduling interference, and improves ILP within a warp. It's worth +14% over stage 5.

**Why Triton loses ground:** Triton has no warp-tile syntax; the stage models it by
forcing `num_warps=8` on the 128×128 tile. That knob changes the whole schedule (fewer
registers per warp, different pipelining), and at 4096 it's a *pessimization* — Triton
drops from 14.3 to 11.6 TFLOP/s. This stage demonstrates the core Triton tradeoff: when
the abstraction doesn't expose the thing you want to control, the nearest knob may fight
the compiler's own heuristics.

| Nsight Compute (stage 6) | Triton | CUDA |
|---|---|---|
| Achieved occupancy % (+ theoretical) | «ncu: occupancy — triton_stage06» | «ncu: occupancy — cuda_stage06» |
| Eligible warps per scheduler | «ncu: eligible warps — triton_stage06» | «ncu: eligible warps — cuda_stage06» |
| Executed IPC | «ncu: ipc — triton_stage06» | «ncu: ipc — cuda_stage06» |
| SMEM bank conflicts | «ncu: bank conflicts — triton_stage06» | «ncu: bank conflicts — cuda_stage06» |

*(There is also `cuda_stage06_5.ncu-rep` for the padded-SMEM variant — compare its bank
conflicts against the unpadded stage 6: «ncu: bank conflicts — cuda_stage06_5».)*

---

## 7. fp16 tensor cores — Triton wins big (49.94 vs 15.37 TFLOP/s)

Both switch to fp16 inputs with fp32 accumulation. CUDA moves to WMMA fragments staged
through shared memory; Triton just removes `input_precision="ieee"` and `tl.dot` emits
HMMA instructions.

**Why Triton is 3.2× faster:** same reason as stage 3, one level up. CUDA's stage-7
kernel is a *naive* tensor-core kernel — synchronous SMEM staging, `__syncthreads()`
between every K-tile, no pipelining — so the tensor cores sit idle waiting on memory.
Triton's fp16 `tl.dot` arrives already double-buffered and pipelined. Tensor cores are so
fast that feeding them becomes the entire problem, and Triton's compiler solves the
feeding problem automatically.

**Why CUDA's number is honest:** 15.4 TFLOP/s is what "just use WMMA" actually gets you.
The gap to Triton here is the cleanest measurement in the ladder of what the Triton
software pipeliner is worth on tensor-core workloads.

| Nsight Compute (stage 7) | Triton | CUDA |
|---|---|---|
| Tensor pipe utilization % | «ncu: tensor % — triton_stage07» | «ncu: tensor % — cuda_stage07» |
| Top warp-stall reason | «ncu: stall — triton_stage07» | «ncu: stall — cuda_stage07» |
| SMEM throughput % | «ncu: smem % — triton_stage07» | «ncu: smem % — cuda_stage07» |
| DRAM throughput % | «ncu: dram % — triton_stage07» | «ncu: dram % — cuda_stage07» |

*Expected signature:* CUDA's tensor-pipe % is a fraction of Triton's, with `barrier`
stalls dominating.

---

## 8. Double buffering — CUDA wins (40.19 vs 37.31 TFLOP/s)

CUDA adds a register-prefetch double buffer (plus stage-5's `float4` loads carried into
the tensor-core path) and jumps 2.6× — its single biggest tensor-core gain. Triton turns
`num_stages=4` and… gets *slower* than its own stage 7 (49.9 → 37.3 at 4096).

**Why CUDA is better here:** double buffering is exactly the kind of optimization
hand-written CUDA excels at — the author knows the tile shape, sizes the buffers, and
overlaps the next tile's loads with the current tile's MMAs, converting stall time
directly into tensor-pipe utilization.

**Why Triton regresses:** stage 7 was already pipelined with Triton's default
`num_stages`; forcing 4 stages on a 128×128×32 tile inflates SMEM per program
(16 → 48 KB in the metrics), which cuts occupancy. It's stage 6's lesson again: turning
a knob the compiler already tuned can go backwards. The knob exists to *expose* the
mechanism, not to improve on the default.

| Nsight Compute (stage 8) | Triton | CUDA |
|---|---|---|
| Tensor pipe utilization % | «ncu: tensor % — triton_stage08» | «ncu: tensor % — cuda_stage08» |
| Achieved occupancy % | «ncu: occupancy — triton_stage08» | «ncu: occupancy — cuda_stage08» |
| SMEM usage / block | «ncu: smem — triton_stage08» | «ncu: smem — cuda_stage08» |
| Long-scoreboard stalls (vs stage 7) | «ncu: stall — triton_stage08» | «ncu: stall — cuda_stage08» |

---

## 9. Swizzling — Triton wins (77.00 vs 46.5 TFLOP/s), but the CUDA stage now does both swizzle levels

Triton's stage remaps the program launch order into grouped super-rows (`GROUP_M=8`) so
concurrently-running tiles share rows of A and columns of B in L2. The CUDA stage
(`mma-swizzled`, `k_mma_swizzled`) does that **and** adds a second, different swizzle:
a CuTe-style SMEM XOR swizzle (`Swizzle<3,3,3>` on A, `<3,3,4>` on B) that makes the
tensor-core fragment loads bank-conflict-free. Triton gets the SMEM swizzle from its
compiler for free — hand-written CUDA has to build it, and building it forces a switch
from `wmma::load_matrix_sync` (which owns its SMEM addressing) to explicit `ldmatrix` +
`mma.sync.m16n8k16` PTX.

**Why both levels matter on the CUDA side:** the L2 grouping alone was worth only ~5%
(the WMMA kernel was stalled on shared memory, not DRAM — NCU showed 16-way bank
conflicts on 75% of shared-load wavefronts). The XOR swizzle removes those conflicts
(~151M → ~0) and is worth another ~11%, taking the stage from 39.4 to 46.5 TFLOP/s.
The L2-group optimum also *moved* when the conflicts disappeared (GROUP_M 8 → 4,
sweepable via `--group-m`) — fixing one bottleneck re-tunes the next.

| Nsight Compute (stage 9) | Triton | CUDA |
|---|---|---|
| L2 hit rate % (vs stage 8!) | «ncu: l2 hit — triton_stage09» | 85.3 (vs 74.4) |
| Shared-load bank conflicts | «ncu: conflicts — triton_stage09» | ≈0 (WMMA path: 151M, 16-way) |
| Tensor pipe utilization % | «ncu: tensor % — triton_stage09» | «ncu: tensor % — cuda_stage09» |

---

## 10. Autotune (Triton) vs cp.async pipeline (CUDA) — Triton wins (91.54 vs 51.9 TFLOP/s)

The two ladders diverge in *what* stage 10 is. Triton runs `@triton.autotune` over the
block/warp/stage config space — the "just use the tool" step, standing in for the
article's CUTLASS stage. CUDA hand-builds a `cp.async` software pipeline (asynchronous
global→SMEM copies overlapped with MMAs), `PIPE_STAGES=4` deep — the depth itself was
autotuned (a 3→4 sweep on GB10 gave +5%; depth 2 collapses to ~24 TFLOP/s; 4 stages ×
12 KB exactly fills the 48 KB static-SMEM limit, so 4 is also the ceiling here).

**Why Triton is better:** autotuning found a schedule 19% faster than its stage 9 —
and 10% faster than cuBLAS-via-torch at this size. The search is the point: nobody
guesses BLOCK_M/BLOCK_N/num_warps/num_stages right for every GPU and size.

**Why the CUDA stage is still the right lesson:** cp.async is *the* mechanism modern
libraries (CUTLASS, cuBLAS) use, and the CUDA kernel shows it explicitly — the circular
SMEM buffer, `__pipeline_commit`/`wait_prior`, priming loops, with the copy destinations
routed through stage 9's XOR swizzle so the staged tiles stay bank-conflict-free. It buys
+12% over stage 9 (46.5 → 51.9) by replacing the register-prefetch round-trip with
direct global→SMEM copies, killing the long-scoreboard stalls. A fixed 256×128 tile is
still being asked to do what Triton solved with search; stage 11 fixes exactly that.

| Nsight Compute (stage 10) | Triton | CUDA |
|---|---|---|
| Tensor pipe utilization % | «ncu: tensor % — triton_stage10» | «ncu: tensor % — cuda_stage10» |
| SM throughput % | «ncu: sm % — triton_stage10» | «ncu: sm % — cuda_stage10» |
| Async-copy (LDGSTS/cp.async) usage | «ncu: cp.async — triton_stage10» | «ncu: cp.async — cuda_stage10» |
| Chosen config (Triton: from autotune log) | «autotune: BLOCK_M×BLOCK_N×BLOCK_K / warps / stages» | 256×128×16, 4 stages (fixed tile, tuned depth) |

---

## 11. Persistent kernels — CUDA wins (77.9 vs 69.64 TFLOP/s): the searched, swizzled schedule

Both launch exactly one block/program per SM and grid-stride over output tiles. Triton
reuses its autotuned stage-10 schedule under the persistent wrapper — and *drops* 24%
doing it (the wrapper constrains the schedule; spills appear). The CUDA kernel
(`mma-persistent-tuned`, `k_mma_persistent_tuned`) carries the configuration the
`stage11_autotune.cu` sweep found best on GB10 — a 128×256×32 block tile with a 64×64
warp tile (4×8 m16n8 tiles per warp, 256 threads), a 4-stage cp.async pipeline in
**96 KB of dynamic shared memory** (double the static limit stage 10 lives under),
GROUP_M=8 L2-grouped tile order in the grid-stride loop, 16-byte cp.async for both
operands, and geometry-matched XOR swizzles (`Swizzle<2,3,3>` A / `<3,3,5>` B — its
512-B B-row stride is a full 8-way bank conflict without them).

**Why persistence itself is ~neutral:** at 4096 the grid has plenty of full waves, so
classic launch/wave-quantization savings are tiny. The TFLOP/s come from the searched
schedule, and this is the first stage where hand-written CUDA *beats* the Triton ladder's
corresponding stage — 77.9 vs 69.6 — and lands within 3% of cuBLAS.

**The measured signature:** warp latency per issued instruction drops 31.4 → 12.3 cycles
(32 independent MMAs per warp per K-step), L2 hit rate is back to 85% (grouped order),
and NCU classifies the kernel as *compute-bound* — the only stage in the ladder that is.
The counter-intuitive metrics are intentional: achieved occupancy is only 14.5% (one
256-thread block per SM at 96 KB SMEM and 254 registers/thread) — the CUTLASS-style
trade of occupancy for ILP and per-warp resources.

| Nsight Compute (stage 11) | Triton | CUDA |
|---|---|---|
| Grid size vs # SMs | «ncu: grid — triton_stage11» | 48 = #SMs |
| SMEM per block | «ncu: smem — triton_stage11» | 96 KB dynamic |
| Registers / occupancy | «ncu: regs — triton_stage11» | 254 regs, 14.5% occupancy (intentional) |
| Warp cycles / issued instruction | «ncu: latency — triton_stage11» | 12.3 (stage 10: 31.4) |

---

## 12. cuBLAS — the shared reference (83.09 vs 82.89 TFLOP/s)

Not a comparison — `torch.matmul` (Triton ladder) and direct cuBLAS calls (CUDA ladder)
hit the same library and agree within 0.3%, which validates that the two harnesses time
the same thing. Two observations worth keeping:

- Best hand-written CUDA (stage 11, 77.9) reaches **~98%** of cuBLAS — up from 52% at
  the start of the day. The two ingredients that closed the gap are exactly the "stuff
  nobody hand-writes twice": a per-shape schedule search (52% → 67%) and swizzled SMEM
  with `mma.sync` fragments replacing the legacy `nvcuda::wmma` path (67% → 98%). What
  cuBLAS keeps in reserve at *other* shapes (split-K, per-arch MMA shapes, epilogue
  fusion) is the remaining CUTLASS machinery.
- Best Triton (stage 10, 91.5) reaches **110%** of cuBLAS-via-torch at this size —
  autotuned Triton is genuinely competitive with the vendor library for plain fp16 GEMM.

| Nsight Compute (stage 12) | value |
|---|---|
| cuBLAS kernel name captured | «ncu: kernel name — cuda_stage12» |
| Tensor pipe utilization % | «ncu: tensor % — cuda_stage12» |
| Achieved occupancy % | «ncu: occupancy — cuda_stage12» |

---

## 13. Conclusions

**Where hand-written CUDA is the better kernel:**

1. **Trivial kernels (stages 1–2):** less abstraction overhead — a scalar thread beats a
   lane-vector program when the memory system is the only bottleneck.
2. **Warp-level control (stage 6):** CUDA can restructure work *within* a block; Triton
   can only nudge `num_warps` and hope the compiler agrees.
3. **Targeted pipelining (stage 8):** a hand-sized register double buffer beat Triton's
   generic `num_stages` knob, which regressed when forced past its tuned default.
4. **Pedagogy:** every CUDA stage isolates exactly one mechanism, so the ladder measures
   what each technique is *actually worth* — Triton's stages 3–5 can't do that because
   the compiler bundles the techniques.

**Where the Triton kernel is better:**

1. **Everything the compiler automates (stages 3–5, 7):** SMEM staging, register tiling,
   128-bit loads, and software pipelining arrive on day one; matching them by hand took
   the CUDA ladder five more stages.
2. **Tensor-core scheduling out of the box (stages 7, 9–10):** feeding HMMA units is a
   scheduling problem the Triton pipeliner + autotuner solve on day one — mid-ladder,
   Triton leads 91.5 vs 51.9. Matching it by hand took the CUDA ladder explicit
   `ldmatrix`/`mma.sync` PTX, a hand-derived XOR swizzle, and a purpose-built autotuner;
   with all three, the final CUDA stage reaches 77.9 and actually beats Triton's
   persistent stage (69.6).
3. **Portability of effort:** the autotuner re-searches per GPU and size automatically;
   the CUDA side needs `stage11_autotune.cu` rerun per GPU, and its winner (128×256×32,
   64×64 warps, 4 stages, GROUP_M=8, swizzled) is frozen into stage 11 for GB10.
4. **Absolute result:** best Triton stage outruns cuBLAS-via-torch here (110%); best
   hand-written CUDA stage lands within 3% of cuBLAS (98%) — but only after adopting
   the same machinery the compilers automate.

**The composite lesson:** the ladder's big jumps happen at different stages in the two
languages *because the languages start from different floors*. In CUDA, value comes from
implementing mechanisms (register tiling ×4, double buffering ×2.6), removing the
hazards the API hides (SMEM XOR swizzle: stages 9–11 gained 11–44%), and then searching
the schedule (stage-11 autotune ×1.2). In Triton, value
comes from unblocking the compiler (fp16 ×4.3, swizzling ×2.1, autotune ×1.2) — and the
two stages where Triton lost (6, 8) are both cases of *overriding* a default the
compiler had already tuned.

<!-- Optional: paste ncu screenshots or `ncu --import <rep> --page details` excerpts below each stage table. -->
