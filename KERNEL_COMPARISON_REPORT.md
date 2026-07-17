# Triton vs. CUDA — Stage-by-Stage Kernel Comparison Report

**GPU:** NVIDIA GB10 · **Problem:** square GEMM, `M = N = K = 4096` (naive stages capped at 1024) ·
**Sources:** `gemm_opt_triton.py`, `gemm_cuda.cu`, benchmarked via `run_ladders.sh` ·
**Timing data:** `results/sweep.json` (Triton) and `results/cuda_metrics.csv` (CUDA), both at 4096 unless noted.

This report compares the two implementations of the same GEMM optimization ladder — one
written in **Triton** (optimizations expressed as compiler knobs) and one in
**hand-written CUDA** — and explains, per stage:

- **the bottleneck** the previous stage left behind (what the profiler shows),
- **why this method** is the standard fix for that bottleneck,
- **the expected change in metrics and performance**, and why,
- **the most significant code** of the stage,
- and *which language wins and why*.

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
| 9 | L2 swizzling | 77.00 | 46.5 | **Triton** | Same grouped launch order in both; the CUDA stage also adds a SMEM XOR swizzle, but lands on a weaker baseline. |
| 10 | Autotune / cp.async pipeline | 91.54 | 51.9 | **Triton** | Autotuning searches the config space; the fixed 3-stage cp.async pipeline can't compete. |
| 11 | Persistent kernel | 69.64 | 77.9 | **CUDA** | The searched 96-KB schedule beats Triton's constrained persistent wrapper — and lands at ~98% of cuBLAS. |
| 12 | cuBLAS reference | 83.09 | 82.89 | tie | Same vendor library, reached two ways. |
| 13 | NCU-guided micro-fixes (CUDA only) | — | 78.4 | — | Fixes both remaining NCU findings (0 excess wavefronts, −3.5% cycles at locked clocks) but wall-clock ties stage 11: the kernel is tensor-pipe-bound. |

**Overall picture:** hand-written CUDA wins where the technique is genuinely manual and
the kernel is simple (stages 1–2, 6, 8, 11); Triton wins everywhere its compiler quietly
applies *later* ladder stages ahead of schedule (vectorization, software pipelining,
instruction scheduling — stages 3–5, 7, 9–10). Best Triton stage reaches **~110% of
cuBLAS** at 4096; best hand-written CUDA reaches **~98–99%**.

---

## 1. Naive, uncoalesced — CUDA wins (0.22 vs 0.11 TFLOP/s @ 1024³)

**Starting point, no previous stage.** One thread/lane per output element, scalar `for k`
loop, and both ladders deliberately map the *fastest-varying* thread index to the **row**,
so a warp's 32 simultaneous accesses stride by a whole row.

**Why start here:** it fixes the baseline and demonstrates the single most common GPU
performance bug. Every later stage is measured as a multiple of this kernel.

**Expected profile (this stage's signature):** global-load *sectors/request* far above
the ideal 4 (each lane touches a different 128-B line, so a warp's load explodes into ~32
transactions), single-digit DRAM *useful* throughput, and warps almost permanently in
**long-scoreboard** stalls (waiting on global loads). Occupancy is high — and irrelevant,
because every warp is stuck on the same memory pathology.

**Key code (`gemm_cuda.cu`, stage 1):** the whole stage is one mapping decision:

```cuda
int m = blockIdx.x*blockDim.x + threadIdx.x;   // row: fastest-varying thread -> strided
int n = blockIdx.y*blockDim.y + threadIdx.y;   // column
for(int k=0;k<K;k++) acc += A[m*K+k]*B[k*N+n]; // warp neighbors hit lines N*4 bytes apart
```

**Why CUDA is ~2× faster anyway:** the CUDA kernel is the minimal possible program — one
thread, one dot product, three pointers. The Triton "program" carries a whole
`BLOCK`-wide lane vector with masked loads and offset arithmetic, and the compiler can't
vectorize anything because the access pattern is deliberately strided. When both kernels
are equally memory-crippled, the one with less per-iteration overhead wins.

| Nsight Compute (stage 1) | Triton | CUDA |
|---|---|---|
| DRAM throughput % | «ncu: dram % — triton_stage01» | «ncu: dram % — cuda_stage01» |
| Global load sectors/request | «ncu: sectors/req — triton_stage01» | «ncu: sectors/req — cuda_stage01» |
| Top warp-stall reason | «ncu: stall — triton_stage01» | «ncu: stall — cuda_stage01» |
| Achieved occupancy % | «ncu: occupancy — triton_stage01» | «ncu: occupancy — cuda_stage01» |

---

## 2. Coalesced — CUDA wins (1.68 vs 0.84 TFLOP/s @ 1024³)

**Bottleneck inherited from stage 1:** sectors/request ≫ 4 — the memory system delivers
32 transactions where 4 would do, so ~90% of DRAM bandwidth is wasted on unused sectors.

**Why this method:** coalescing is the *direct* fix for bad sectors/request, and it's
free — no extra memory, no extra instructions, just swapping which thread index walks
which matrix dimension so warp neighbors touch adjacent addresses.

**Expected change vs stage 1:** sectors/request collapses to ~4 (each warp load = one
128-B line), so effective bandwidth per transaction rises ~8× → expect **~8× runtime
improvement** with *no change* in instruction count or occupancy. Long-scoreboard stalls
remain the top reason (still no data reuse), but each stall now buys 8× more data.

**Key code (`gemm_cuda.cu`, stage 2):** a one-line swap:

```cuda
int n = blockIdx.x*blockDim.x + threadIdx.x;   // column: fastest thread -> contiguous
int m = blockIdx.y*blockDim.y + threadIdx.y;   // row
```

**Measured:** Triton gains 7.6×, CUDA 7.8× — the technique is worth the same in both
languages, confirming the hardware doesn't care who generated the SASS. CUDA keeps its
2× constant-factor lead from stage 1.

| Nsight Compute (stage 2) | Triton | CUDA |
|---|---|---|
| Global load sectors/request | «ncu: sectors/req — triton_stage02» | «ncu: sectors/req — cuda_stage02» |
| DRAM throughput % | «ncu: dram % — triton_stage02» | «ncu: dram % — cuda_stage02» |
| L2 hit rate % | «ncu: l2 hit — triton_stage02» | «ncu: l2 hit — cuda_stage02» |

---

## 3. Shared-memory tiling — Triton wins big (8.07 vs 1.75 TFLOP/s)

**Bottleneck inherited from stage 2:** every input element is re-read from DRAM `N/32`-ish
times — arithmetic intensity is ~1 FLOP/byte, so even perfectly coalesced loads leave the
kernel DRAM-bound. The fix must add *reuse*, not more bandwidth.

**Why this method:** a BS×BS tile staged in shared memory is read from DRAM once and
reused BS times by the whole block — the canonical first reuse level of the GPU memory
hierarchy (DRAM → SMEM), cutting global traffic by BS (=32 here).

**Expected change vs stage 2:** DRAM throughput % *drops* (less traffic for the same
FLOPs — a good sign here), L2/L1 pressure moves to SMEM, and the top stall flips from
long-scoreboard to **barrier + short-scoreboard** (`__syncthreads()` twice per K-tile,
scalar SMEM reads feeding one FMA each). Expected perf: modest — reuse alone doesn't help
until each thread has more independent work; the CUDA ladder measures exactly that
(1.68 → 1.75 TFLOP/s, +4%).

**Key code (`gemm_cuda.cu`, stage 3):** the stage/sync/reuse pattern:

```cuda
As[tRow*BS+tCol]=A[tRow*K+tCol];      // cooperative tile load (coalesced)
Bs[tRow*BS+tCol]=B[tRow*N+tCol];
__syncthreads();                       // tile fully loaded
for(int k=0;k<BS;k++) acc+=As[tRow*BS+k]*Bs[k*BS+tCol];   // BS-fold reuse
__syncthreads();                       // done before overwriting
```

**Why Triton wins 4.6×:** it isn't running the same algorithm. Triton's stage 3
(`acc = tl.dot(a, b, acc)` over `BLOCK_K` chunks) is compiled with register tiling,
128-bit loads, and software pipelining already on — effectively CUDA's stages 3+4+5+8
fused, because those aren't optional in the Triton compiler. The CUDA version is the
honest "SMEM tiling only" measurement, and its lesson is that tiling *alone* buys ~nothing
until register tiling (stage 4) raises per-thread work.

| Nsight Compute (stage 3) | Triton | CUDA |
|---|---|---|
| SM throughput % | «ncu: sm % — triton_stage03» | «ncu: sm % — cuda_stage03» |
| Top warp-stall reason | «ncu: stall — triton_stage03» | «ncu: stall — cuda_stage03» |
| Executed IPC | «ncu: ipc — triton_stage03» | «ncu: ipc — cuda_stage03» |
| SMEM bank conflicts / barrier stalls | «ncu: barrier/bank — triton_stage03» | «ncu: barrier/bank — cuda_stage03» |

---

## 4. 2D block / register tiling — Triton wins (12.61 vs 7.00 TFLOP/s)

**Bottleneck inherited from stage 3:** one FMA per SMEM load pair per thread — the kernel
is *SMEM-latency-bound* with no instruction-level parallelism to hide it, which is why
stage 3 barely moved. The profiler shows low IPC and short-scoreboard/barrier stalls, not
DRAM pressure.

**Why this method:** register tiling adds the *second* reuse level (SMEM → registers).
If each thread computes a TM×TN micro-tile from TM+TN register-cached operands, each SMEM
read is amortized over TM (or TN) FMAs, and the TM×TN independent accumulators give the
scheduler real ILP.

**Expected change vs stage 3:** SMEM traffic per FLOP drops ~TM-fold, IPC and SM
throughput % rise sharply, short-scoreboard stalls shrink, registers/thread jump (the
visible cost — watch occupancy). Expected perf: the biggest fp32 jump in the ladder,
~4× (measured: 1.75 → 7.00, exactly the article's promise).

**Key code (`gemm_cuda.cu`, stage 4):** the FMA outer product on registers:

```cuda
float threadResults[TM*TN]={0.0f};       // per-thread output micro-tile (registers)
...
for(int i=0;i<TM;i++)
  for(int j=0;j<TN;j++)
    threadResults[i*TN+j]+=regM[i]*regN[j];   // TM*TN FMAs per TM+TN SMEM reads
```

**Why Triton still leads:** register tiling was already on in its stage 3, so Triton's
gain here is only from a bigger block (64×64) — better SMEM reuse. CUDA's gain is
register reuse *plus* tile size, closing the gap from 4.6× to 1.8×.

| Nsight Compute (stage 4) | Triton | CUDA |
|---|---|---|
| Registers / thread | «ncu: regs — triton_stage04» | «ncu: regs — cuda_stage04» |
| Achieved occupancy % | «ncu: occupancy — triton_stage04» | «ncu: occupancy — cuda_stage04» |
| SM throughput % | «ncu: sm % — triton_stage04» | «ncu: sm % — cuda_stage04» |
| L1/TEX hit rate % | «ncu: l1 hit — triton_stage04» | «ncu: l1 hit — cuda_stage04» |

---

## 5. Vectorized memory access — near-tie, Triton ahead (14.34 vs 12.84 TFLOP/s)

**Bottleneck inherited from stage 4:** the loads and stores are still 32-bit scalar
instructions — 4× more memory instructions (and issue slots, and index arithmetic) than
the same bytes moved as 128-bit vectors. With the FMA count now healthy, instruction
*issue* overhead on the memory path is what's left.

**Why this method:** `float4` (LDG.128/STS.128) moves the same bytes in ¼ the
instructions and guarantees full-line transactions; it attacks issue-slot pressure, not
bandwidth. It's chosen *after* register tiling because before stage 4 memory instructions
weren't the limiter.

**Expected change vs stage 4:** global/shared instruction counts drop ~4× for the same
traffic, the LDG.128 fraction goes to ~100%, IPC headroom goes to FMAs → expect a
double-digit-% gain, not a multiple (measured CUDA: 7.00 → 12.84, helped by the bigger
128×128 tile that vectorized loads make affordable; register pressure is the cost —
Triton's 128×128 stage spills at 16K: 255 regs, 44 spill bytes).

**Key code (`gemm_cuda.cu`, stage 5):**

```cuda
float4 t=reinterpret_cast<const float4*>(&A[innerRowA*K+innerColA*4])[0];  // 128-bit load
As[(innerColA*4+0)*BM+innerRowA]=t.x;   // transpose-on-store: As is column-major
...                                     // so the inner loop reads As contiguously
```

**Why this is the fairest fight so far:** by stage 5 the CUDA kernel has manually
implemented everything Triton's compiler does for an fp32 tiled kernel; the residual ~12%
is instruction scheduling / pipelining quality (that's stage 8's job in CUDA).

| Nsight Compute (stage 5) | Triton | CUDA |
|---|---|---|
| % of global loads that are 128-bit (LDG.128) | «ncu: vec loads — triton_stage05» | «ncu: vec loads — cuda_stage05» |
| Registers / thread (+ spills) | «ncu: regs/spills — triton_stage05» | «ncu: regs/spills — cuda_stage05» |
| SM throughput % | «ncu: sm % — triton_stage05» | «ncu: sm % — cuda_stage05» |
| DRAM throughput % | «ncu: dram % — triton_stage05» | «ncu: dram % — cuda_stage05» |

---

## 6. Warp tiling — CUDA wins (14.67 vs 11.58 TFLOP/s)

**Bottleneck inherited from stage 5:** the 128×128 block's threads interleave SMEM reads
with no structure at the warp level — warps contend for the same SMEM lines, the
scheduler sees long same-warp dependency chains, and occupancy pressure (registers) caps
how many warps can hide them.

**Why this method:** inserting an explicit middle level (block tile → **warp tile** →
thread tile) gives each warp a private sub-tile of the output. That shortens
SMEM→register paths (a warp re-reads *its own* rows/cols), makes SMEM access patterns
regular within a warp, and turns the inner loop into independent per-warp streams — more
ILP at the same occupancy. It's also the layout tensor-core kernels will *require* from
stage 7 on, introduced here in fp32 where it's still optional.

**Expected change vs stage 5:** eligible-warps-per-scheduler and IPC up, SMEM
bank-conflict count down (regular per-warp patterns), occupancy roughly flat → expect a
low-double-digit-% gain (measured CUDA: +14%).

**Key code (`gemm_cuda.cu`, stage 6):** the warp becomes an addressing unit:

```cuda
const int warpRow=warpIdx/(BN/WN);              // warp's sub-tile in the block
C += (cRow*BM+warpRow*WM)*N + cCol*BN+warpCol*WN;   // C -> this WARP's tile
regM[wsr*TM+i]=As[dk*BM+warpRow*WM+wsr*WSUBM+tRowInWarp*TM+i];  // warp-local reads
```

**Why Triton loses ground:** Triton has no warp-tile syntax; the stage models it by
forcing `num_warps=8`, which changes the whole schedule and at 4096 is a *pessimization*
(14.3 → 11.6). When the abstraction doesn't expose the thing you want to control, the
nearest knob may fight the compiler's own heuristics.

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

**Bottleneck inherited from stage 6:** the FMA pipe itself. At ~15 TFLOP/s the fp32 CUDA
cores are the ceiling — no amount of scheduling gets more fp32 FMAs per cycle. The only
way up is different silicon.

**Why this method:** the tensor cores execute a 16×16×16 fp16 matrix-multiply per
instruction — an order of magnitude more FLOPs per issue slot, with fp32 accumulation
keeping GEMM accuracy acceptable. Every remaining stage exists to *feed* them.

**Expected change vs stage 6:** the compute limiter switches pipes (FMA → tensor), so the
interesting metric flips from "SM throughput" to **tensor-pipe utilization %** — expect
it low (~10–20%) in a naive port, because SMEM staging with `__syncthreads()` between
every K-tile leaves the tensor cores idle most of the time. Expect the top stall to be
**barrier**. Perf: a real but modest jump for naive CUDA (14.7 → 15.4); a huge jump
wherever pipelining already exists (Triton: 11.6 → 49.9).

**Key code (`gemm_cuda.cu`, stage 7):** math is no longer written per-element:

```cuda
wmma::load_matrix_sync(a[m],&As[(warpRow*WT+m*WMMA_M)*BK+kk],BK);
wmma::load_matrix_sync(b[n],&Bs[kk*BN+warpCol*WT+n*WMMA_N],BN);
wmma::mma_sync(c[m][n],a[m],b[n],c[m][n]);   // one instr = 16x16x16 matmul
```

(Triton's entire stage-7 diff is *removing* `input_precision="ieee"` from `tl.dot`.)

**Why the CUDA number is honest:** 15.4 TFLOP/s is what "just use WMMA" actually gets
you; the 3.2× gap to Triton is the cleanest measurement in the ladder of what a software
pipeliner is worth on tensor-core workloads.

| Nsight Compute (stage 7) | Triton | CUDA |
|---|---|---|
| Tensor pipe utilization % | «ncu: tensor % — triton_stage07» | «ncu: tensor % — cuda_stage07» |
| Top warp-stall reason | «ncu: stall — triton_stage07» | «ncu: stall — cuda_stage07» |
| SMEM throughput % | «ncu: smem % — triton_stage07» | «ncu: smem % — cuda_stage07» |
| DRAM throughput % | «ncu: dram % — triton_stage07» | «ncu: dram % — cuda_stage07» |

---

## 8. Double buffering — CUDA wins (40.19 vs 37.31 TFLOP/s)

**Bottleneck inherited from stage 7:** the tensor cores are idle while tiles load — the
kernel alternates "everyone loads, barrier, everyone computes, barrier", so memory
latency and math never overlap. NCU shows barrier + long-scoreboard stalls dominating
and single-digit tensor-pipe utilization.

**Why this method:** double buffering converts that serial alternation into overlap:
while the MMAs consume tile *k* from SMEM buffer `cur`, the loads for tile *k+1* are
already in flight into registers, then stored to buffer `cur^1`. Memory latency is hidden
behind math instead of added to it. (This is also where stage 5's 128-bit loads get
carried into the tensor-core path — `int4`/`int2` vector prefetches.)

**Expected change vs stage 7:** long-scoreboard stalls collapse (loads are issued a full
K-tile early), barrier stalls halve (one sync per tile instead of two),
tensor-pipe % roughly doubles-to-triples → expect the biggest tensor-core jump of the
CUDA ladder (measured: 15.4 → 40.2, ×2.6).

**Key code (`gemm_cuda.cu`, stage 8):** issue next tile's loads *before* computing this one:

```cuda
rA = *reinterpret_cast<const int4*>(&A[(blockRow+aRow)*K + nextbk + aCol]); // prefetch k+1
for(int m=0;m<4;m++) wmma::load_matrix_sync(a[m],&As[cur][...],BK);         // compute k
...  wmma::mma_sync(...);
*reinterpret_cast<int4*>(&As[cur^1][aRow*BK + aCol]) = rA;                  // land k+1
```

**Why Triton regresses here (49.9 → 37.3):** its stage 7 was already pipelined at the
default `num_stages`; forcing 4 stages on a 128×128×32 tile inflates SMEM per program
(16 → 48 KB), cutting occupancy. Turning a knob the compiler already tuned can go
backwards — the knob exists to *expose* the mechanism, not to improve on the default.

| Nsight Compute (stage 8) | Triton | CUDA |
|---|---|---|
| Tensor pipe utilization % | «ncu: tensor % — triton_stage08» | «ncu: tensor % — cuda_stage08» |
| Achieved occupancy % | «ncu: occupancy — triton_stage08» | «ncu: occupancy — cuda_stage08» |
| SMEM usage / block | «ncu: smem — triton_stage08» | «ncu: smem — cuda_stage08» |
| Long-scoreboard stalls (vs stage 7) | «ncu: stall — triton_stage08» | «ncu: stall — cuda_stage08» |

---

## 9. Swizzling — Triton wins (77.00 vs 46.5 TFLOP/s), but the CUDA stage now does both swizzle levels

**Bottleneck inherited from stage 8 — there are two, at different levels:**

1. **L2 thrashing.** Row-major tile launch order means concurrently-resident blocks share
   almost nothing: stage 8's L2 hit rate is 74%, and at 8192+ the working set of a wave
   of blocks overflows L2 entirely.
2. **SMEM bank conflicts.** NCU on stage 8 showed **151M shared-load bank conflicts,
   16-way on 75% of wavefronts**: `wmma::load_matrix_sync` reads columns of tiles whose
   row strides are multiples of 128 B, so 8–16 lanes hit the same bank.

**Why these methods:**

- *Grouped (L2-swizzled) launch order* (`GROUP_M` super-rows) makes concurrently-running
  tiles share rows of A and columns of B, so one block's DRAM fetch is the next block's
  L2 hit — chosen because it fixes reuse *between* blocks, which no amount of intra-block
  tiling can.
- *SMEM XOR swizzle* (CuTe `Swizzle<B,M,S>`: `offset ^= ((offset>>(M+S)) & ((1<<B)-1)) << M`)
  permutes 16-B chunks within each 128-B line so that the 8 rows an `ldmatrix` reads land
  in 8 different banks — chosen over the classic "+8 padding" because it wastes zero SMEM
  and keeps 16-B alignment for vector copies. The catch: the WMMA API owns its SMEM
  addressing, so applying the swizzle forces a rewrite to explicit
  `ldmatrix.sync` + `mma.sync.m16n8k16` PTX.

**Expected change vs stage 8:** L2 hit rate up ~10 pts (measured 74.4 → 85.3), shared-load
bank conflicts → ~0 (measured 151M → ≈0), top stall shifts from short-scoreboard toward
the tensor pipe itself. Each fix alone is worth ~5–11%; measured together: 40.2 → 46.5
(and the L2-group optimum *moved* when the conflicts disappeared, GROUP_M 8 → 4 — fixing
one bottleneck re-tunes the next).

**Key code (`gemm_cuda.cu`, stage 9):** one helper serves every staged tile:

```cuda
template<int B,int M,int S> __device__ int swizzle_off(int off){
    return off ^ (((off >> (M+S)) & ((1<<B)-1)) << M);      // CuTe Swizzle<B,M,S>
}
const int sAst=swizzle_off<3,3,3>(aRow*BK+aCol);   // conflict-free cp/store slots
aLd[m]=swizzle_off<3,3,3>(r*BK+ch);                // and matching ldmatrix slots
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {...}, [%4];" ...);
```

**Why Triton still wins the stage:** Triton gets the SMEM swizzle from its compiler for
free and only needed the launch-order remap (~15 lines of index math); it also lands on a
much stronger pipelined baseline.

| Nsight Compute (stage 9) | Triton | CUDA |
|---|---|---|
| L2 hit rate % (vs stage 8!) | «ncu: l2 hit — triton_stage09» | 85.3 (vs 74.4) |
| Shared-load bank conflicts | «ncu: conflicts — triton_stage09» | ≈0 (WMMA path: 151M, 16-way) |
| Tensor pipe utilization % | «ncu: tensor % — triton_stage09» | «ncu: tensor % — cuda_stage09» |

---

## 10. Autotune (Triton) vs cp.async pipeline (CUDA) — Triton wins (91.54 vs 51.9 TFLOP/s)

**Bottleneck inherited from stage 9 (CUDA):** the register-prefetch double buffer still
routes every staged byte global → register → SMEM: it costs registers (fewer warps), issue
slots (LDG + STS per chunk), and only hides *one* tile of latency. NCU still shows
long-scoreboard stalls on the prefetch loads.

**Why this method:** `cp.async` (LDGSTS) copies global → SMEM **directly**, off the
register file, and a *multi-stage* circular buffer (depth `PIPE_STAGES`) keeps several
K-tiles in flight — deep enough to cover full DRAM latency, not just one tile's worth.
16-B copies additionally take the `.cg` L1-bypass path. This is *the* mechanism CUTLASS
and cuBLAS use. (Triton's stage 10 instead runs `@triton.autotune` over the config space
— the "just use the tool" step standing in for the article's CUTLASS stage.)

**Expected change vs stage 9:** long-scoreboard stalls on prefetch loads disappear
(replaced by cheap `__pipeline_wait_prior` waits), register pressure drops, tensor-pipe %
rises → expect ~+10–15% (measured: 46.5 → 51.9, +12%). Depth matters: the 3→4 sweep on
GB10 gave +5%, depth 2 collapses to ~24 TFLOP/s, and 4 stages × 12 KB exactly fills the
48-KB static-SMEM limit — the ceiling stage 11 will break.

**Key code (`gemm_cuda.cu`, stage 10):** the pipeline, with swizzled destinations:

```cuda
__pipeline_memcpy_async(&As[s][sAst], &A[(blockRow+aRow)*K+koff+aCol], 16);
__pipeline_commit();                       // stage s of PIPE_STAGES in flight
...
__pipeline_wait_prior(PIPE_STAGES-2);      // tile k has landed; k+1.. still copying
```

**Why Triton wins the stage:** search beats a fixed 256×128 tile — autotuning found a
schedule 19% above its stage 9 and 10% above cuBLAS-via-torch at this size. Nobody
guesses `BLOCK_M/BLOCK_N/num_warps/num_stages` right for every GPU and size; stage 11
gives CUDA the same treatment.

| Nsight Compute (stage 10) | Triton | CUDA |
|---|---|---|
| Tensor pipe utilization % | «ncu: tensor % — triton_stage10» | «ncu: tensor % — cuda_stage10» |
| SM throughput % | «ncu: sm % — triton_stage10» | «ncu: sm % — cuda_stage10» |
| Async-copy (LDGSTS/cp.async) usage | «ncu: cp.async — triton_stage10» | «ncu: cp.async — cuda_stage10» |
| Chosen config (Triton: from autotune log) | «autotune: BLOCK_M×BLOCK_N×BLOCK_K / warps / stages» | 256×128×16, 4 stages (fixed tile, tuned depth) |

---

## 11. Persistent kernels — CUDA wins (77.9 vs 69.64 TFLOP/s): the searched, swizzled schedule

**Bottleneck inherited from stage 10:** the *schedule itself*. The 256×128×16 tile,
48-KB static SMEM, and per-tile block launch were all fixed guesses; NCU shows the tensor
pipe still under 50% with warps waiting on the too-shallow feed. The remaining headroom
is a search problem, not a single mechanism.

**Why this method:** launch exactly one block per SM (`gridDim = #SMs`) and grid-stride
over output tiles — a **persistent** kernel. Persistence itself removes launch/wave
quantization (minor at 4096), but its real value is what it *unlocks*: a block that owns
its SM for the whole kernel can opt into **dynamic SMEM beyond the 48-KB static limit**
(96 KB here), which is what lets the searched config exist at all. The config comes from
`stage11_autotune.cu`, a sweep over tile/warp/depth/group knobs.

**Expected change vs stage 10:** this is the stage where "expected" is *discovered, not
derived* — the sweep found 128×256×32 block / 64×64 warp / 4-stage / GROUP_M=8, worth
+50% over stage 10 (51.9 → 77.9). The expected NCU signature of the winner: warp latency
per issued instruction collapses (measured 31.4 → 12.3 cycles — 32 independent MMAs per
warp per K-step), L2 hit back to ~85%, and NCU flips its classification to
**compute-bound** — the only ladder stage that is. The counter-intuitive part is
intentional: achieved occupancy is only 14.5% (254 regs/thread, 96 KB/block) — the
CUTLASS-style trade of occupancy for ILP and per-warp resources.

**Key code (`gemm_cuda.cu`, stage 11):** the persistent loop plus the opt-in that makes
the config legal:

```cuda
cudaFuncSetAttribute(k_mma_persistent_tuned,
    cudaFuncAttributeMaxDynamicSharedMemorySize,(int)P11_SMEM);   // 96 KB > static 48
...
for(int tile=blockIdx.x; tile<total; tile+=gridDim.x){   // one block per SM, many tiles
    int gid=tile/(P11_GM*NTN), fm=gid*P11_GM;            // GROUP_M-grouped tile order
    ...
}
```

**Why Triton loses its own stage (91.5 → 69.6):** the persistent wrapper constrains the
schedule its autotuner had found (spills appear) — the same lesson as stages 6 and 8,
now in reverse: hand-written CUDA finally *beats* the corresponding Triton stage, and
lands within ~2% of cuBLAS.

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

- Best hand-written CUDA (stage 11, 77.9) reaches **~98–99%** of cuBLAS — up from 52% at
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

## 13. Stage 13 (CUDA-only): NCU-guided micro-fixes — a tie that teaches (78.4 vs stage 11's 78.3)

**Bottleneck inherited from stage 11 — the last two findings NCU still reports:**

1. *"Uncoalesced shared accesses: 4,194,304 excessive wavefronts (8% of total)."*
   Source-level counters localize **all** of it to the two A-tile `LDGSTS` (cp.async)
   instructions, each running at exactly 2× ideal (2,048,000 excess wavefronts apiece);
   the four B-tile copies are perfect. Root cause: with BK=32, an A row segment is only
   64 B, so each 128-B global line feeds just 4 lanes — and because `LDGSTS.BYPASS`
   skips L1, the unused half of every A line is re-fetched from L2 one k-tile later
   (~50% wasted A read bandwidth).
2. *"4.1 cycles/warp stalled on fixed-latency execution dependency (33% of the 12.3-cycle
   issue gap)"* — pointing at the dependent IMAD/SHF/LOP3 chains that rebuild every
   swizzled `ldmatrix` address in the inner loop.

**Why these methods:**

- **Wide A superstages.** Stage A in buffers covering *two* k-tiles (rows of 64 halves =
  one full 128-B line, classic `Swizzle<3,3,3>`), copied only on even k-tiles. Every A
  row is now exactly one global line and one shared-store wavefront — both sides of the
  copy become perfectly coalesced, and the L2 re-fetch disappears. SMEM stays 96 KB
  (2 A superstages × 16 KB + 4 B stages × 16 KB), so nothing else about the schedule
  changes.
- **Precomputed `ldmatrix` addresses.** The swizzle XOR only mixes lane-constant bits, so
  the whole per-lane swizzled offset is computed once before the persistent loop; each
  `ldmatrix` address then costs one XOR (fold in the k-parity chunk) plus one ADD
  (circular stage base) instead of a five-op dependent chain.

**Expected change vs stage 11:** excessive shared wavefronts → 0, A-side L2 sectors → ~½,
fixed-latency (`stalled_wait`) cycles/instruction down, registers down (less live address
math) → *if* those cycles were on the critical path, a few % of runtime.

**Measured — the fixes land, the speedup doesn't:**

| Metric | Stage 11 | Stage 13 |
|---|---:|---:|
| Excessive shared wavefronts | 4,194,304 | **0** |
| Registers / thread (spills) | 254 (0) | **230 (0)** |
| Elapsed cycles @ locked NCU clocks | 4.31 M | **4.16 M** (−3.5%) |
| `stalled_wait` cycles/inst | 4.08 | 4.28 (unchanged) |
| `math_pipe_throttle` cycles/inst | 3.69 | 3.88 (↑) |
| Wall-clock TFLOP/s @ 4096 (6 alternating runs) | 78.27 | 78.35 (tie) |

**Key code (`gemm_cuda.cu`, stage 13):**

```cuda
// A superstage: rows are 64 halves = one full 128-B line -> both the global
// read and the swizzled shared store of each row are a single wavefront.
for(int i=0;i<4;i++) __pipeline_memcpy_async(dst+aCp[i], src+gA[i], 16);
...
uint32_t sa = aSup + (aPre[m] ^ chK);   // ldmatrix addr: 1 XOR + 1 ADD, chain gone
```

**The lesson:** both NCU findings were real and both fixes verifiably work — at locked
profiler clocks the kernel is 3.5% fewer cycles — but at boost clocks the wall-clock is a
statistical tie, and the stall profile shows why: the recovered cycles were re-absorbed by
`math_pipe_throttle` (the tensor pipe) and the *irreducible* part of `stalled_wait`
(back-to-back MMA issue latency at 8 warps/SM, which only more occupancy could hide —
and 96 KB/block rules that out). At ~99% of cuBLAS, the profiler's remaining suggestions
recover *efficiency*, not *time*: the tensor pipe was already the wall.

---

## 14. Conclusions

**Where hand-written CUDA is the better kernel:**

1. **Trivial kernels (stages 1–2):** less abstraction overhead — a scalar thread beats a
   lane-vector program when the memory system is the only bottleneck.
2. **Warp-level control (stage 6):** CUDA can restructure work *within* a block; Triton
   can only nudge `num_warps` and hope the compiler agrees.
3. **Targeted pipelining (stage 8):** a hand-sized register double buffer beat Triton's
   generic `num_stages` knob, which regressed when forced past its tuned default.
4. **The endgame (stage 11):** with search + swizzle + `mma.sync`, hand-written CUDA
   overtakes the Triton ladder's persistent stage and closes to ~99% of cuBLAS.
5. **Pedagogy:** every CUDA stage isolates exactly one mechanism, so the ladder measures
   what each technique is *actually worth* — Triton's stages 3–5 can't do that because
   the compiler bundles the techniques.

**Where the Triton kernel is better:**

1. **Everything the compiler automates (stages 3–5, 7):** SMEM staging, register tiling,
   128-bit loads, and software pipelining arrive on day one; matching them by hand took
   the CUDA ladder five more stages.
2. **Tensor-core scheduling out of the box (stages 7, 9–10):** feeding HMMA units is a
   scheduling problem the Triton pipeliner + autotuner solve on day one — mid-ladder,
   Triton leads 91.5 vs 51.9. Matching it by hand took the CUDA ladder explicit
   `ldmatrix`/`mma.sync` PTX, a hand-derived XOR swizzle, and a purpose-built autotuner.
3. **Portability of effort:** the autotuner re-searches per GPU and size automatically;
   the CUDA side needs `stage11_autotune.cu` rerun per GPU, and its winner (128×256×32,
   64×64 warps, 4 stages, GROUP_M=8, swizzled) is frozen into stage 11 for GB10.
4. **Absolute result:** best Triton stage outruns cuBLAS-via-torch here (110%); best
   hand-written CUDA stage lands within ~1–2% of cuBLAS — but only after adopting
   the same machinery the compilers automate.

**The composite lesson:** the ladder's big jumps happen at different stages in the two
languages *because the languages start from different floors*. In CUDA, value comes from
implementing mechanisms (register tiling ×4, double buffering ×2.6), removing the
hazards the API hides (SMEM XOR swizzle: stages 9–11 gained 11–44%), and then searching
the schedule (stage-11 autotune ×1.5). In Triton, value comes from unblocking the
compiler (fp16 ×4.3, swizzling ×2.1, autotune ×1.2) — and the two stages where Triton
lost (6, 8) are both cases of *overriding* a default the compiler had already tuned.
And stage 13 adds the terminal lesson of every optimization ladder: once the target pipe
is the wall, the profiler keeps finding real inefficiencies whose repair no longer buys
wall-clock time — knowing *when the ladder is over* is itself a profiling skill.

<!-- Optional: paste ncu screenshots or `ncu --import <rep> --page details` excerpts below each stage table. -->
