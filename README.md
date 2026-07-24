# GEMM Optimization Ladder — Triton & CUDA

Two implementations of the matmul optimization progression from
[*Learn CUTLASS the Hard Way*](https://www.kapilsharma.dev/posts/learn-cutlass-the-hard-way/)
(and Simon Boehm's SGEMM series): one in **Triton** (`gemm_opt_triton.py`, where
optimizations become compiler knobs) and one in **raw CUDA** (`gemm_cuda.cu`,
where every optimization is hand-written). Both walk the same technique-by-technique
ladder, with each stage independently runnable and benchmarked so you can
reproduce each jump yourself.

- **[Triton ladder](#triton-ladder)** — `gemm_opt_triton.py`
- **[CUDA ladder](#cuda-ladder)** — `gemm_cuda.cu`
- **[One driver for both](#one-driver-for-both-ladders-run_ladderssh)** — `run_ladders.sh`

## Poster

A one-page summary of the CUDA ladder (built from `main.tex`, sources in
`presentation/`):

![GEMM optimization poster](presentation/poster.png)

Requires a CUDA GPU with `torch` + `triton` (Triton ladder) and `nvcc` + cuBLAS
(CUDA ladder).

## Test environment

All numbers in this repo were measured on:

| | |
|---|---|
| **GPU** | NVIDIA GB10 (Grace Blackwell, 48 SMs, `sm_121`, 99 KB opt-in shared memory/block) |
| **Driver** | 580.159.03 |
| **CUDA toolkit** | 13.0 (`nvcc` V13.0.88), linking cuBLAS |
| **Compiler flags** | `nvcc -O3 -lineinfo -arch=sm_121 gemm_cuda.cu -lcublas` (see `Makefile` / `run_ladders.sh`) |
| **Python** | 3.12.13 — `torch` 2.12.1+cu130, `triton` 3.7.1 |
| **OS** | Ubuntu, Linux 6.17 (NVIDIA kernel) |

## Project structure

```
.
├── gemm_cuda.cu                  # CUDA ladder: 11 hand-written stages + cuBLAS baseline
├── gemm_opt_triton.py            # Triton ladder: same techniques as compiler knobs
├── stage11_autotune.cu           # standalone autotuner for the stage-11 kernel geometry
├── Makefile                      # builds gemm_cuda / stage11_autotune (ARCH, NVCC overridable)
├── run_ladders.sh                # one driver: build, benchmark sweeps, charts, ncu captures
├── requirements.txt              # Python deps (torch, triton, matplotlib, ...)
├── README.md                     # this file
├── KERNEL_COMPARISON_REPORT.md   # per-stage deep dive: bottleneck, method, metrics, key code
├── Summarized_Report_CUDA.md     # condensed report (also as .pdf)
├── Summarized_Report_CUDA.pdf
├── gemm_metrics.csv              # single-size metrics snapshot
├── plotting/                     # chart generators (invoked by run_ladders.sh)
│   ├── compare_stages.py         #   Triton-vs-CUDA per-technique comparison
│   ├── plot_gemm.py              #   per-ladder throughput/speedup charts
│   └── plot_*.py                 #   runtime, speedup, throughput variants
├── charts/                       # generated PNGs (throughput, speedup, %cuBLAS, ...)
├── results/                      # benchmark outputs
│   ├── cuda_<size>.csv           #   per-size CUDA ladder results (512 ... 16384)
│   ├── cuda_sweep.csv, sweep.json#   multi-size sweep data behind the charts
│   ├── cuda_metrics.csv          #   ncu-derived per-stage metrics
│   └── ncu/                      #   Nsight Compute .ncu-rep per stage (not in delivery zip)
├── tutorials_python/             # Triton official tutorials (scripts)
└── tutorials_jupyter/            # same tutorials as notebooks
```

---

## One driver for both ladders: `run_ladders.sh`

`run_ladders.sh` is the single entry point for **both** ladders. It benchmarks
the selected ladder(s) across one or more matrix sizes, regenerates **every
chart** in `charts/`, and can capture a **Nsight Compute `.ncu-rep` per stage**.
It handles the build, the multi-size sweep, the single-size metrics, and all the
plot scripts for you.

```bash
./run_ladders.sh                       # both ladders, sizes 512..4096, all charts
./run_ladders.sh --lang cuda           # only the CUDA ladder
./run_ladders.sh --lang triton         # only the Triton ladder
./run_ladders.sh --sizes 1024,4096     # sweep just these sizes
./run_ladders.sh --stages 7,9,11       # only these stages (partial charts)
./run_ladders.sh --ncu --lang cuda     # + one .ncu-rep per CUDA stage
sudo ./run_ladders.sh --ncu --stages 11 --ncu-size 2048   # profile just stage 11
```

### Arguments (`run_ladders.sh`)

| Argument | Default | Meaning |
|---|---|---|
| `--lang {cuda\|triton\|both}` | `both` | Which ladder(s) to run. |
| `--sizes LIST` | `512,1024,2048,4096` | Comma-separated square sizes to sweep. |
| `--stages LIST` | `all` | Comma-separated stage ids (or `all`). Applies to benchmarking **and** ncu. A subset produces **partial charts** (only the chosen stages appear). |
| `--summary-size N` | largest of `--sizes` | Size for the single-size metric CSVs and most charts. |
| `--iters N` | harness default | Timed iterations per stage (CUDA). |
| `--no-plots` | — | Skip chart generation (benchmark only). |
| `--ncu` | off | Capture a `.ncu-rep` for every selected stage of every selected ladder. |
| `--ncu-set NAME` | `full` | ncu section set: `basic`, `full`, `detailed`, `roofline`, … |
| `--ncu-size N` | `--summary-size` | Matrix size used for ncu profiling (use a smaller one for speed). |
| `--ncu-dir DIR` | `results/ncu` | Output directory for `.ncu-rep` files. |
| `--arch ARCH` | `sm_121` | `nvcc -arch` for the CUDA build (`sm_89` RTX 4060, `sm_90` H100, …). |

**Nsight Compute reports.** `--ncu` writes one `results/ncu/<lang>_stageNN.ncu-rep`
per selected stage — open them with `ncu-ui results/ncu/cuda_stage11.ncu-rep`.
For the CUDA ladder, the harness is invoked in `--profile` mode (one clean
launch, reference GEMM and correctness checks skipped) so the profiled stage
kernel is the only launch ncu captures. For Triton, the single profiled launch
is wrapped in an NVTX range (`gemm_profile`) and isolated with
`--nvtx-include "gemm_profile/"`, keeping ncu off the compile/autotune launches.
Profiling needs GPU performance-counter access, so run under **`sudo`** (the
driver falls back to `/usr/local/cuda/bin/ncu`), or [enable non-admin
profiling](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm).

---

# Triton ladder

`gemm_opt_triton.py` reimplements the article's progression in **Triton**, with
every stage independently runnable and benchmarked so you can reproduce each jump.

```bash
python gemm_opt_triton.py --list          # show the stages
python gemm_opt_triton.py --stage 7       # run one stage, print its metrics
python gemm_opt_triton.py --all           # run all stages, print the metrics table
python gemm_opt_triton.py --all --csv metrics.csv    # also dump metrics to CSV
python gemm_opt_triton.py --stage 9 --size 8192      # run stage 9 at 8192^3
sudo $(which python) gemm_opt_triton.py --all --ncu  # Nsight Compute HW counters
```

## Command-line arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--list` | flag | — | Print the 12 stages and their article-step mapping, then exit. Does not touch the GPU. |
| `--stage N` | int | — | Run a single stage `N` (1–12) and print its metrics row. Lets you reproduce/measure one optimization in isolation. |
| `--stages LIST` | str | — | Run a **subset** of stages (comma-separated ids, e.g. `3,5,9`). Works with the normal run, `--sweep`, and `--ncu`. |
| `--all` | flag | — | Run every stage in order and print the full metrics table (adds the `xNaive` and `%cuBLAS` ratio columns, which need the stage-1 and cuBLAS references). |
| `--size N` | int | `4096` | Square problem size `M = N = K = N`. Applies to all tiled stages; the two scalar naive stages are **capped at 1024** regardless (see below). Try `2048`, `8192`, etc. |
| `--sweep` | flag | — | Benchmark **every stage across several sizes** (`--sizes`) and write the results to a JSON store for plotting. This is the input to `plotting/plot_gemm.py`. |
| `--sizes LIST` | str | `512,1024,2048,4096` | Comma-separated matrix sizes for `--sweep`. Naive stages are still capped at 1024 and de-duplicated. |
| `--csv PATH` | str | — | Also write the collected metrics (one row per stage run) to a CSV file at `PATH`. Works with `--stage`/`--all`. |
| `--out PATH` | str | see note | Write results to a **JSON results store** (reusable by `plotting/plot_gemm.py`). Defaults to `results/sweep.json` for `--sweep` and `results/ncu.json` for `--ncu`; for `--stage`/`--all` it is written only if given. |
| `--ncu` | flag | — | Profile the selected stage(s) with **Nsight Compute** instead of the normal benchmark, reporting measured hardware counters (memory-pipeline %, **L2 bandwidth**, L2 hit rate, tensor-core utilization, occupancy). Combine with `--stage N` or `--all`. Requires the `ncu` binary and GPU performance-counter permission (see below). |

Exactly one of `--list`, `--stage`, `--stages`, `--all`, or `--sweep` is used per invocation; with none of them the help text is printed. `--size`, `--sizes`, `--csv`, `--out`, and `--ncu` are modifiers.

> There is also a hidden `--_profile_kernel N` flag. **You never call it directly** — it's the entry point ncu uses when `--ncu` re-launches this script as a child process to profile a single kernel.

## The important caveat: Triton is not CUDA

The article writes raw CUDA, so it manually implements every optimization.
**Triton is a tile-level language, and its compiler does many of those
optimizations for you.** When you write a tiled `tl.dot` kernel, Triton
*already* emits coalesced global loads, stages tiles through shared memory,
caches operands in registers, and vectorizes to 128-bit loads — you don't
write any of that yourself.

So this is **not** a line-by-line port. Instead each article step is mapped
onto the thing that actually controls it in Triton. Some steps are genuine
knobs you turn; others are "this is automatic, here's the knob that exposes the
underlying effect." The table below is explicit about which is which.

| # | Article step | Triton stage | Manual in CUDA / automatic in Triton? |
|---|---|---|---|
| 1 | Naive | `naive-uncoalesced` — lane vector spans **rows** (strided loads) | Manual (we hand-write the access pattern) |
| 2 | Global Memory Coalescing | `coalesced` — lane vector spans **columns** (contiguous loads) | **Manual here** (per-lane access pattern), automatic in tiled kernels |
| 3 | Shared Memory Caching | `shared-mem-tiling` — `tl.dot`, 32×32×32 tile | **Automatic** — using a tile + `tl.dot` stages through SMEM |
| 4 | 1D + 2D Block Tiling | `2d-block-tiling` — 64×64×32 tile | **Knob** — block size (register reuse is automatic) |
| 5 | Vectorized Memory Access | `vectorized` — 128×128×32 tile | **Automatic** — Triton emits 128-bit loads; block size is the knob |
| 6 | Warp Tiling | `warp-tiling` — 128×128×32, `num_warps=8` | **Knob** — `num_warps` (warp subtiling is automatic) |
| 7 | 16-bit GEMM + WMMA/Tensorcores | `fp16-tensorcore` — fp16 in / fp32 acc | **Automatic** — `tl.dot` on fp16 emits HMMA tensor-core ops |
| 8 | Double Buffering | `double-buffering` — `num_stages=4` | **Knob** — `num_stages` drives the software pipeliner |
| 9 | Swizzling | `swizzling-l2` — grouped order, `GROUP_M=8` | **Manual here** — program reordering for L2 reuse |
| 10 | CUTLASS | `autotuned` — `@triton.autotune` over the config space | **Knob** — let the tool pick block/warps/stages |
| 11 | Persistent kernels | `persistent` — autotuned schedule + `NUM_SMS` programs, grid-stride over tiles | **Manual here** — grid-stride tile loop on top of the stage-10 autotuned schedule |
| 12 | (baseline) | `cublas-torch` — `torch.matmul` | The vendor library to beat |

### Why the fp32 stages force `input_precision="ieee"`

Stages 3–6 are fp32 and deliberately pass `input_precision="ieee"` to `tl.dot`,
which forces plain FMA math and **disables TF32 tensor cores**. This keeps the
story honest: the fp32 stages run on the CUDA cores (like the article's
pre-tensor-core kernels), so the big jump at stage 7 — switching to fp16 and
letting `tl.dot` fire the HMMA tensor cores — is a real, visible transition
rather than being hidden by TF32 already being on.

## Stage-by-stage detail

**1 · naive-uncoalesced** — Each program owns a `BLOCK`-wide vector of lanes and
runs a scalar `for k` loop. Here the lanes span consecutive **rows** of one
column, so `A[offs_m, k]` and the `C` store stride by a full row across lanes —
one memory transaction per lane (uncoalesced). This is the slow baseline.

**2 · coalesced** — Identical kernel, but the lane vector spans consecutive
**columns** of one row, so `B[k, offs_n]` and the `C` store are contiguous
across lanes and the hardware fuses them into one transaction. Same arithmetic,
same output — only the access pattern changes, and it's worth ~8× on GB10.

> **Why a lane vector and not one-element-per-program?** Coalescing is an
> *intra-warp* effect: it depends on whether the lanes of a warp address
> contiguous or strided memory. A scalar one-element-per-program kernel has no
> per-lane address vector, so permuting the program→element map does *nothing*
> (both variants measure identically). Giving each program a vector of lanes is
> what lets the coalesced-vs-strided distinction actually appear in Triton. From
> stage 3 on, the tiled `tl.dot` kernel gets coalescing from the compiler for free.

**3 · shared-mem-tiling** — Switch to a real tiled kernel: load `BLOCK_M×BLOCK_K`
and `BLOCK_K×BLOCK_N` tiles and multiply with `tl.dot`. Merely by tiling +
`tl.dot`, Triton stages operands through shared memory. Small 32×32×32 tile.

**4 · 2d-block-tiling** — Grow the tile to 64×64×32. Each program now produces a
64×64 output block; Triton keeps the accumulator in registers (the article's 2D
register tiling), giving more arithmetic per byte loaded.

**5 · vectorized** — Grow to 128×128×32. Triton automatically issues 128-bit
(`ld.global.v4`) vectorized loads for contiguous tiles — the article's `float4`
step — so here the knob is simply a larger, well-shaped tile.

**6 · warp-tiling** — Same 128×128×32 tile, but `num_warps=8`. This changes how
Triton partitions the tile across warps (the article's warp-subtile hierarchy),
which is exposed in Triton as `num_warps`.

**7 · fp16-tensorcore** — Inputs become fp16 with fp32 accumulation. `tl.dot`
now lowers to tensor-core `HMMA` instructions automatically. This fuses the
article's "16-bit GEMM" and "WMMA/Tensorcores" steps and is the largest jump.

**8 · double-buffering** — `num_stages=4` turns on Triton's software pipeliner,
which multi-buffers the K-loop loads so the next tile is fetched (via `cp.async`)
while the current one feeds the tensor cores — the article's double buffering.

**9 · swizzling-l2** — Reorder program IDs into `GROUP_M`-tall super-blocks
(`GROUP_M=8`) so concurrently-running tiles share rows of A / columns of B and
hit in L2. This is the "Swizzling" section and is done by hand in the kernel.

**10 · autotuned** — `@triton.autotune` searches block sizes, `num_warps`, and
`num_stages` and picks the best schedule per shape — the role CUTLASS's
collective builders play (automatically composing the whole memory pipeline).

**11 · persistent** — Launch exactly `NUM_SMS` programs (one resident per SM)
and have each walk many output tiles via a grid-stride loop, instead of one
program per tile. **Cumulative**: this is stage 10 (the autotuned schedule) *plus*
persistence — the persistent kernel is wrapped in the **same `@triton.autotune`**
config space, so it keeps the full tuned tile/warps/stages/swizzle schedule and
just adds the grid-stride loop. Amortizes launch/scheduling overhead. For a big
GEMM (which already has plenty of tiles to fill the SMs) it lands just under the
autotuned stage; persistence pays off more for many small GEMMs or fused
schedules.

**12 · cublas-torch** — `torch.matmul` in fp16, i.e. cuBLAS, as the reference
target.

## Metrics collected

Each stage reports the following. The point of the extra metrics beyond TFLOPS
is to explain *why* a stage is faster or slower — memory footprint, on-chip
resource usage, and register pressure are the levers behind the throughput.

| Column | Meaning | How it's measured | Why it matters |
|---|---|---|---|
| `ms` | Kernel latency (milliseconds) | `triton.testing.do_bench` (time-bounded, steady-state, flushes L2 between reps) | Raw wall-clock cost. |
| `TFLOPS` | Throughput | `2·M·N·K / time` | The headline performance number. |
| `bandwidth_gbs` (CSV/JSON) | Effective memory bandwidth (GB/s) | minimum operand traffic `(M·K+K·N+M·N)·bytes / time` | Useful DRAM traffic per second; high when memory-bound, low once compute-bound. Plotted by `plotting/plot_gemm.py`. |
| `xNaive` | Speedup vs stage 1 | `tflops / tflops[stage 1]` | Cumulative improvement (only in `--all`). |
| `%cuBLAS` | Efficiency vs vendor | `tflops / tflops[cuBLAS stage 12]` | How close to cuBLAS you are (only in `--all`). >100% means you beat it. |
| `peakMB` | Peak GPU memory (MB) | `torch.cuda.max_memory_allocated()` around the run | Global-memory footprint. See caveat below. |
| `smemKB` | **Shared memory per block (KB)** | Triton `CompiledKernel.metadata.shared` | Grows with tile size and again with double buffering; a key occupancy limiter. `--` for non-Triton cuBLAS. |
| `regs` | **Registers per thread** | Triton `CompiledKernel.n_regs` | Rises with tile size; high values cut occupancy. `--` for cuBLAS. |
| `spill` | **Register spills** | Triton `CompiledKernel.n_spills` | Non-zero means the tile no longer fits in registers and spills to local memory — a performance cliff. |
| `rel_err` | Max relative error | vs an fp32 `torch.matmul` reference | Correctness. ~1e-6 for fp32, ~1e-3 for fp16 (fp16 has ~3 decimal digits). |

The CSV adds an `io_mb` column: the **pure operand footprint** `(M·K + K·N + M·N)·bytes`,
which is the clean per-stage memory number without benchmarking overhead.

### Measurement caveats

- **`peakMB` includes `do_bench`'s L2-flush buffer** (a large scratch tensor,
  roughly constant across stages) plus the A/B/C operands. So it's dominated by
  that fixed buffer; the *stage-varying* signal in it is the fp32→fp16 drop
  (operands halve). For the clean operand-only footprint, use `io_mb` in the CSV.
- **Registers/shared memory come straight from the compiled kernel**, so they
  are exact, not estimated. These are the most stage-discriminating metrics.
- The two **naive stages are far slower (~100–1000×)**, so they are capped at
  `N=1024` even when `--size` is larger (`NAIVE_MAX_SIZE`). TFLOPS is a rate, so
  the number stays representative. Everything from stage 3 runs at full `--size`.
- **Absolute TFLOPS depend on your GPU.** The article's numbers are from one
  specific card; the *shape of the curve* is the point, not the absolute values.

## Hardware profiling with Nsight Compute (`--ncu`)

The metrics above are either compile-time figures (registers, shared memory) or
coarse runtime counters (time, allocated memory). They do **not** tell you the
*measured* hardware behaviour — the achieved DRAM bandwidth, the L2 hit rate, or
whether the tensor cores are actually busy. Those come from hardware performance
counters, which is what [Nsight Compute](https://developer.nvidia.com/nsight-compute)
(`ncu`) reads.

```bash
python gemm_opt_triton.py --stage 9 --ncu           # profile one stage
python gemm_opt_triton.py --all --ncu --size 4096   # profile every stage
```

### How it works

`ncu` profiles by launching the target program itself, so `--ncu` makes this
script re-launch **itself** as a child process under `ncu` (via the hidden
`--_profile_kernel N` flag). The child compiles/autotunes the kernel, then does
**exactly one** kernel launch wrapped in an NVTX range named `gemm_profile`.
`ncu` is told `--nvtx-include "gemm_profile/"`, so it profiles only that single
launch and ignores all the compilation, autotuning, and reference-check kernels.
This isolates one clean instance of the exact kernel each stage uses.

### Metrics reported

| Column | ncu counter | Meaning |
|---|---|---|
| `dur(us)` | `gpu__time_duration.sum` | Kernel duration (microseconds; source is ns, converted). |
| `Mem%` | `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` | Memory-pipeline throughput as % of peak. High → memory-bound. |
| `L2BW(GB/s)` | derived: `lts__t_bytes.sum / duration` | **Measured** memory bandwidth. On GB10 (unified memory, no `dram__` counters) L2 traffic is the best measured proxy. |
| `SM%` | `sm__throughput.avg.pct_of_peak_sustained_elapsed` | Overall SM (compute) utilization as % of peak. High → compute-bound. |
| `TC%` | `sm__pipe_tensor_subpipe_hmma_cycles_active...` | Tensor-core (HMMA) pipe active as % of peak. ~0 for the fp32 stages, jumps at stage 7. |
| `L2hit%` | `lts__t_sector_hit_rate.pct` | L2 cache hit rate. This is what stage 9 (swizzling) is designed to raise. |
| `L2_GB` | `lts__t_bytes.sum` | Actual bytes moved through L2 (GB). Shows how much traffic caching saved. |
| `occ%` | `sm__warps_active.avg.pct_of_peak_sustained_active` | Achieved occupancy. Falls when registers/shared memory per block get large. |

These are exactly the counters that *explain the roofline*: `Mem%` vs `SM%`
tells you whether a stage is memory- or compute-bound, `TC%` confirms the
tensor cores light up at stage 7, and `L2hit%` should visibly rise at stage 9.

> **Arch note:** GB10 is an integrated Grace-Blackwell chip with **unified
> LPDDR5X memory and no discrete `dram__` counters**, so this script uses
> `gpu__compute_memory_throughput` and L2 (`lts__`) traffic instead, and the
> Blackwell tensor counter is `sm__pipe_tensor_subpipe_hmma_cycles_active`
> (renamed from `..._op_...`). On a discrete GPU you can swap `dram__throughput`
> / `dram__bytes` back into `NCU_METRICS` for true DRAM figures.

`--ncu` also writes a JSON results store (default `results/ncu.json`) so the
counters can be re-plotted later.

### Permission requirement (important)

Reading GPU performance counters requires elevated permission. Without it, `ncu`
(and even `ncu --query-metrics`) fails with:

```
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access
NVIDIA GPU Performance Counters on the target device 0.
```

The script detects this and prints guidance. To fix it, either:

- **Run with sudo:** `sudo $(which python) gemm_opt_triton.py --all --ncu`, or run
  the whole command under `sudo -E env PATH=$PATH ...` to keep your venv; **or**
- **Allow non-admin profiling** permanently by setting the driver module option
  `NVreg_RestrictProfilingToAdminUsers=0` and rebooting — see
  <https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm>.

> Note: because this benchmark box requires a password for `sudo`, the `--ncu`
> path was validated up to the permission boundary (command construction, NVTX
> isolation, and CSV parsing were tested); the live counter values come out when
> you run it with profiling permission.

## Example run (NVIDIA GB10 / DGX Spark, `--all --size 4096`)

Numbers are illustrative and will differ on your hardware:

```
   #  stage                  dt        ms    TFLOPS   xNaive  %cuBLAS   peakMB  smemKB  regs  spill   rel_err
  -----------------------------------------------------------------------------------------------------------
   1  naive-uncoalesced    fp32    19.605      0.11     1.0x     0.1%    281.0      --    24      0   1.3e-06
   2  coalesced            fp32     2.521      0.85     7.8x     1.0%    314.6      --    28      0   1.2e-06
   3  shared-mem-tiling    fp32    15.659      8.78    80.1x    10.6%    503.3     8.0    64      0   0.0e+00
   4  2d-block-tiling      fp32    11.927     11.52   105.2x    13.9%    503.3    16.0   128      0   0.0e+00
   5  vectorized           fp32     9.104     15.10   137.8x    18.2%    503.3    32.0   255     44   0.0e+00
   6  warp-tiling          fp32    11.659     11.79   107.6x    14.2%    503.3    32.0   224      0   0.0e+00
   7  fp16-tensorcore      fp16     2.691     51.08   466.3x    61.5%    402.7    16.0   128      0   3.5e-04
   8  double-buffering     fp16     3.574     38.45   351.0x    46.3%    402.7    48.0   134      0   3.7e-04
   9  swizzling-l2         fp16     1.743     78.84   719.8x    95.0%    402.7    48.0   134      0   3.6e-04
  10  autotuned            fp16     1.498     91.72   837.4x   110.5%    402.7    32.0   224      0   3.5e-04
  11  persistent           fp16     1.588     86.53   789.9x   104.3%    402.7    96.0   255     20   3.5e-04
  12  cublas-torch         fp16     1.656     82.98   757.6x   100.0%    503.3      --    --     --   3.7e-04
```

### What the metrics reveal

- **Coalescing alone is worth ~8×**: stage 1 → 2 (0.11 → 0.85 TFLOPS) changes
  *nothing but the memory access pattern* — same scalar-K kernel, same output —
  yet flipping the lane vector from strided rows to contiguous columns lets the
  hardware fuse each warp's loads into one transaction.
- **Shared memory tracks the optimization exactly**: 0 → 8 → 16 → 32 KB as the
  tile grows, then jumps to **48 KB at double buffering** (num_stages=4 keeps
  several K-tiles resident at once). This is the on-chip cost of the pipeline.
- **Register spilling explains the fp32 wall**: stage 5 (fp32, 128×128) needs
  **255 registers and spills 44** — the accumulator no longer fits, so throughput
  stalls. fp16 (stage 7+) does the same tile in ~128 regs with **zero spills**,
  which is part of why the tensor-core switch is such a large jump.
- **fp16 halves the memory footprint** (peakMB 503 → 403; `io_mb` in the CSV
  shows 201 → 100 MB for the operands).
- **The tensor-core transition (stage 7) and swizzling (stage 9) dominate**, and
  the **autotuned kernel (stage 10) actually beats cuBLAS** here (110.5%): Triton's
  search found a better schedule than the vendor library for 4096³ fp16 on GB10.
  The **persistent kernel (stage 11) is autotuned + persistence**, so it also
  clears cuBLAS (104.3%), landing just under the plain autotuned stage.

The overall lesson matches the article: coalescing and tiling get you off the
floor, but specialized compute (tensor cores) and a fully-tuned, well-pipelined
schedule are where the real throughput lives — and the shared-memory / register
metrics show the on-chip resource cost you pay to get there.

## Storing results & plotting the charts

Measurement is **decoupled from plotting**: the benchmark writes a JSON results
store, and a separate script (`plotting/plot_gemm.py`) reads it to draw the charts.
So you measure once and can re-plot (restyle, add charts, change which size to
summarize) any time without touching the GPU.

### 1. Measure and store

```bash
# Sweep every stage across several sizes -> results/sweep.json
python gemm_opt_triton.py --sweep --sizes 512,1024,2048,4096 --out results/sweep.json

# (optional) hardware counters -> results/ncu.json
sudo $(which python) gemm_opt_triton.py --all --ncu --size 4096 --out results/ncu.json
```

The JSON store records the GPU name, timestamp, sizes, and one row per
`(stage, size)` with all metrics (TFLOPS, `bandwidth_gbs`, shared memory,
registers, spills, …). It's plain JSON — easy to diff, archive, or load into
pandas.

### 2. Plot from the stored results

```bash
python plotting/plot_gemm.py --in results/sweep.json --outdir charts
```

This reproduces the article's performance-analysis charts plus summaries, as
PNGs in `charts/`:

| File | Chart | Mirrors |
|---|---|---|
| `per_stage_vs_cublas.png` | Small-multiples grid: **each stage's throughput vs cuBLAS across matrix sizes** | The article's per-stage "kernel vs PyTorch" bar charts |
| `throughput_by_stage.png` | TFLOPS progression across all 12 stages (fp32/fp16/cuBLAS colored), with a cuBLAS reference line | The article's overall progression |
| `pct_of_cublas.png` | Efficiency (% of cuBLAS) per stage | The article's "% of PyTorch" figures |
| `bandwidth_by_stage.png` | Effective memory bandwidth (GB/s) per stage | The article's Bandwidth (GB/s) column |
| `speedup_by_stage.png` | Cumulative speedup (xNaive) per stage, log scale (`plotting/plot_speedup.py`) | The article's speedup ladder |
| `ncu_counters.png` | Measured tensor-core % and L2 hit % per stage (only if `results/ncu.json` exists) | The article's NCU profiling section |

`plotting/plot_gemm.py` options: `--in` (results JSON), `--outdir` (PNG directory),
`--size` (which size the summary charts use; default = largest measured),
`--ncu` (path to the optional counter JSON). Colors follow a CVD-safe palette
(blue = Triton kernel / fp32, green = fp16, orange = cuBLAS).

---

# CUDA ladder

`gemm_cuda.cu` is the raw-CUDA companion. Every stage is a **hand-written CUDA
kernel** implementing one optimization from the same article / Simon Boehm's
SGEMM series. The harness benchmarks and verifies each stage, stores the results,
and the plot scripts draw the speedup ladder.

Where the Triton version turns optimizations into *compiler knobs*, this version
implements each one **by hand** — the coalesced access pattern, the shared-memory
tiles, the register micro-tiles, the `float4` loads, the warp sub-tiling, and the
WMMA tensor-core fragments are all written out explicitly.

## Build & run

The easiest path is `./run_ladders.sh --lang cuda` (build + benchmark + all CUDA
charts). To do it by hand:

```bash
nvcc -O3 -arch=sm_121 gemm_cuda.cu -lcublas -o gemm_cuda
./gemm_cuda --size 4096 --csv results/cuda_metrics.csv --json results/cuda.json
python plotting/plot_speedup.py --in results/cuda_metrics.csv \
    --out charts/cuda_speedup_by_stage.png \
    --title "CUDA GEMM optimization ladder (NVIDIA GB10, 4096³)"
```

`-arch=sm_121` targets GB10 (Grace-Blackwell). Change it for another GPU
(`sm_89` for RTX 4060, `sm_90` for H100, …). WMMA needs `sm_70+`.

### Arguments (`gemm_cuda`)

| Argument | Default | Meaning |
|---|---|---|
| `--size N` | `4096` | Square problem size `M=N=K`. Must be a multiple of 128. |
| `--stages LIST` | all | Comma-separated stage ids to run (or `all`). |
| `--naive-max N` | `1024` | Cap for the two naive stages (they are `O(1)` work/thread and far slower). |
| `--iters N` | `20` | Timed iterations per stage (naive stages use `max(3, N/4)`). |
| `--warmup N` | `3` | Untimed warmup iterations per stage. |
| `--profile` | off | One clean launch per stage, no reference GEMM / correctness check — for capturing a single kernel under `ncu`. |
| `--csv PATH` | — | Write per-stage metrics to CSV. |
| `--json PATH` | — | Write per-stage metrics to a JSON store (for re-plotting). |

## The stages

| # | Stage | Precision | What is hand-written |
|---|---|---|---|
| 1 | `naive-uncoalesced` | fp32 | 1 thread/output; consecutive threads stride **rows** → uncoalesced global access. |
| 2 | `coalesced` | fp32 | Same kernel; consecutive threads span **columns** → the warp's accesses fuse. |
| 3 | `smem-tiling` | fp32 | 32×32 shared-memory block tile, one output per thread. |
| 4 | `2d-blocktiling` | fp32 | 64×64 tile, each thread computes a 4×4 **register** micro-tile. |
| 5 | `vectorized` | fp32 | 128×128 tile, 8×8/thread, **128-bit `float4`** loads/stores, transposed `As`. |
| 6 | `warptiling` | fp32 | 128×128 tile split into per-warp 64×64 sub-tiles (warp reuse hierarchy). |
| 7 | `wmma-shared` | fp16 | First tensor-core stage: WMMA 16×16×16 fragments, fp32 accumulate, **keeping the shared-memory tiling** from stages 3–6, each warp a 2×2 fragment tile (operand reuse). |
| 8 | `wmma-doublebuf` | fp16 | WMMA with a **256×128 tile, 4×4 warp layout (4×2 fragments/warp), a register-prefetch double buffer** overlapping the next tile's loads with tensor-core math, and **128-bit `int4`/`int2` vectorized loads** (carrying stage 5's `float4` step into the tensor-core path). Matches the article's WMMA kernel. Needs `size % 256 == 0`. |
| 9 | `mma-swizzled` | fp16 | The double-buffered tile under **both swizzle levels**: (a) **grouped ("swizzled") block scheduling** (`--group-m`, default 4 — swept optimum) so concurrent blocks share A rows / B columns and hit in L2, and (b) a **CuTe-style SMEM XOR swizzle** (`Swizzle<3,3,3>` on A, `<3,3,4>` on B) that makes fragment loads bank-conflict-free. The XOR swizzle can't be expressed under the WMMA API (`load_matrix_sync` owns its SMEM addressing), so stages 9–11 switch to explicit **`ldmatrix` + `mma.sync.m16n8k16` PTX**. Kills the 16-way conflicts on 75% of shared-load wavefronts that the WMMA path suffered. |
| 10 | `mma-pipelined` | fp16 | **Software pipelining via `cp.async`**: stages `PIPE_STAGES=4` K-tiles in shared memory through *asynchronous* global→shared copies (4 was autotuned on GB10 — it exactly fills the 48 KB static-SMEM limit; override with `nvcc -DPIPE_STAGES=N`), keeping several tiles in flight so future-tile copies overlap the current tile's tensor-core math — a deeper, truly-async double buffer. Cumulative: the `cp.async` *destinations* go through stage 9's XOR swizzle, so the staged tiles keep the bank-conflict-free layout. |
| 11 | `mma-persistent-tuned` | fp16 | **Persistent kernel, autotuned** (see `stage11_autotune.cu`): launches exactly `#SMs` blocks (one resident per SM), each walking many output tiles via a grid-stride loop. On top of persistence it carries the config the knob sweep found best on GB10: **128×256×32 block tile, 64×64 warp tile** (4×8 m16n8 tiles/warp, 256 threads), a **4-stage `cp.async` pipeline in 96 KB of *dynamic* shared memory** (past the 48 KB static limit that constrains stage 10), **`GROUP_M=8` L2-grouped tile order**, **16-byte `cp.async` for both tiles** (the L1-bypass path), and geometry-specific XOR swizzles (**`Swizzle<2,3,3>` on A, `<3,3,5>` on B** — its 512-B B-row stride is a full 8-way bank conflict without them). Ends at **~98% of cuBLAS**. |
| 12 | `cublas` | fp16 | `cublasGemmEx` tensor-core path — the vendor reference to beat. |

**Every stage keeps the previous stage's optimizations and adds one more** — the
ladder is cumulative. (The first tensor-core stage, `wmma-shared`, already keeps
the shared-memory tiling from stages 3–6, so "add tensor cores" is a real step up
from warp tiling, not a naive from-scratch WMMA kernel.)

Correctness for every stage is checked against a **pedantic (non-TF32) fp32
cuBLAS reference** using the Frobenius-norm relative error
`‖C−ref‖ / ‖ref‖` (robust to the near-zero output elements that random ±1 inputs
produce). fp32 stages match to ~1e-7; fp16 stages to ~2.6e-4 (expected for fp16).

## Example results (NVIDIA GB10, `--size 4096`)

```
  # stage              dt      size         ms    TFLOPS    xNaive  %cuBLAS    rel_err
  ------------------------------------------------------------------------------------------
  1 naive-uncoalesced  fp32    1024      9.951      0.22      1.0x     0.3%    5.9e-07
  2 coalesced          fp32    1024      1.277      1.68      7.8x     2.1%    5.9e-07
  3 smem-tiling        fp32    4096     77.230      1.78      8.2x     2.3%    0.0e+00
  4 2d-blocktiling     fp32    4096     21.380      6.43     29.8x     8.2%    0.0e+00
  5 vectorized         fp32    4096     10.526     13.06     60.5x    16.6%    0.0e+00
  6 warptiling         fp32    4096      9.423     14.59     67.6x    18.6%    0.0e+00
  7 wmma-shared        fp16    4096      8.884     15.47     71.7x    19.7%    2.6e-04
  8 wmma-doublebuf     fp16    4096      3.523     39.01    180.8x    49.7%    2.6e-04
  9 mma-swizzled       fp16    4096      3.006     45.72    211.9x    58.3%    2.6e-04
 10 mma-pipelined      fp16    4096      2.605     52.76    244.5x    67.2%    2.6e-04
 11 mma-persistent-tuned fp16  4096      1.765     77.87    360.8x    99.2%    2.6e-04
 12 cublas             fp16    4096      1.751     78.47    363.6x   100.0%    2.6e-04
```

> **Thermal note:** GB10 is a low-power integrated part, so under sustained load
> (a long multi-size sweep, or the fp32 stages heating the chip before the fp16
> ones) the clocks throttle and the fp16 stages — which cluster tightly around
> 39–43 TFLOPS — can shuffle order by a few TFLOPS run-to-run. The table above is
> a fresh, cooled single-size run; the multi-size sweep numbers scatter more.

### What this shows (and how it differs from the Triton ladder)

- **Coalescing alone is ~8×** (stage 1→2) — same as the Triton result; just the
  memory access pattern.
- **Tiling + registers + vectorization** climb from ~8× to ~60× — the classic
  CUDA-core SGEMM progression.
- **Tensor cores alone are not automatically faster.** The first tensor-core stage
  (stage 7, `wmma-shared` — WMMA on top of the same shared-memory tiling) only
  matches the fp32 warptiling kernel (~13.8 vs 14.6) — the tensor cores sit idle
  waiting on memory. Simply "using tensor cores" is not a win without the memory
  pipeline to feed them.
- **Double buffering unlocks the tensor cores** (stage 8): overlapping the next
  tile's global loads (now **128-bit `int4`/`int2` vectorized**, carrying stage 5's
  `float4` step forward) with the current tile's MMA jumps throughput from ~15 to
  **~39 TFLOPS — a ~2.6× step over warptiling.** This reproduces the article's
  "WMMA beats warp tiling" result (there it was 1.27× on an RTX 4090; the step is
  bigger here because our plain WMMA stage starts lower).
- **Two different "swizzles" fix two different problems** (stage 9, ~39 → ~46
  TFLOPS, +18%). The grouped block order raises **L2** reuse (a grid-level,
  global-memory effect), and the SMEM XOR swizzle removes **bank conflicts** (an
  intra-block, shared-memory effect — the WMMA path was eating 16-way conflicts on
  75% of shared-load wavefronts). They're orthogonal and compose; CUTLASS kernels
  do both. Getting the second one required dropping `wmma::load_matrix_sync` for
  raw `ldmatrix`/`mma.sync` PTX, because the WMMA API computes its own SMEM
  addresses and can't be swizzled from outside.
- **Software pipelining (`cp.async`) stacks on top** (stage 10, **~46 → ~52
  TFLOPS**, with the 4-stage depth autotuned — depth 2 collapses, so the pipeline
  needs at least 2 tiles in flight *ahead of* the consumer). Truly-async
  global→shared copies replace the register-prefetch round-trip, killing the
  long-scoreboard stalls the register double buffer left behind.
  *(Watch the tail:* `__pipeline_wait_prior(N)` must use a shrinking count near the
  last tiles, or it returns early and reads a tile before its copy lands — a
  subtle, nondeterministic bug the Frobenius check caught.)
- **The searched schedule is the biggest single step** (stage 11,
  `mma-persistent-tuned`, **~78 TFLOPS, +50% over stage 10, ~98% of cuBLAS**).
  Persistence itself (one block per SM, grid-stride over tiles) is ~neutral at
  4096 — what pays is the autotuned configuration it carries (see
  `stage11_autotune.cu`): a **128×256×32 tile with a 64×64 warp tile** (32
  independent MMAs per warp per K-step — NCU's warp latency drops 31 → 12
  cycles/instruction), a **4-stage pipeline in 96 KB of dynamic shared memory**
  (double stage 10's static limit), **L2-grouped tile ordering**, **16-byte
  `cp.async` for both operands**, and geometry-matched XOR swizzles (its 512-B
  B-row stride would be a full 8-way bank conflict unswizzled). It's the only
  kernel in the ladder NCU classifies as *compute-bound* — and note its achieved
  occupancy is a mere 14%: the CUTLASS-style trade of occupancy for ILP and
  per-warp resources, working as intended.
- **The hand-written ladder ends at ~98% of cuBLAS (78 vs 80 TFLOPS).** Two
  ingredients closed what used to be a 2× gap: per-shape schedule search
  (55% → 67%) and bank-conflict-free `mma.sync` fragments in place of the legacy
  `nvcuda::wmma` path (67% → 98%). What cuBLAS still has in reserve at other
  shapes — split-K, deeper instruction scheduling, per-arch MMA shapes — is
  exactly the CUTLASS machinery, but for a plain 4096³ fp16 GEMM on GB10 the
  ladder now demonstrates essentially all of it.
- **Contrast with Triton:** the Triton ladder's autotuned kernel hit **~93
  TFLOPS and beat cuBLAS-via-torch at this size**, with the compiler supplying
  the pipelining, swizzling, and instruction selection automatically. The CUDA
  ladder now matches the vendor library too — but it took explicit `ldmatrix`/
  `mma` PTX, a hand-derived XOR swizzle, and a purpose-built autotuner to get
  there. That asymmetry of effort is the whole reason CUTLASS (and Triton) exist.

## Autotuning stage 11 on your own hardware (`stage11_autotune.cu`)

Stage 11's shipped configuration (128×256×32 tile, 64×64 warp tile, 4 pipeline
stages, `GROUP_M=8`) was found by a knob sweep **on a GB10** — on a different
GPU the best point will move (different SM count, shared-memory size, DRAM
bandwidth, register file). `stage11_autotune.cu` is that sweep, kept in the
repo so you can rerun it anywhere. Its kernel is structurally identical to the
shipping `k_mma_persistent_tuned` — cp.async pipeline, XOR-swizzled SMEM
(`Swizzle<3,3,log2(row-stride)-3>`, derived per geometry), `ldmatrix`/`mma.sync`
fragments — so its winners transfer 1:1 to the `P11_*` defines:

```bash
# 1. Build (set -arch to your GPU: sm_80 A100, sm_86 RTX30, sm_89 RTX40, sm_90 H100, ...)
nvcc -O3 -arch=sm_121 stage11_autotune.cu -lcublas -o stage11_autotune

# 2. Run at the size(s) you care about
./stage11_autotune --size 4096 --iters 15
./stage11_autotune --size 8192 --iters 8      # optima can shift with size!
```

Every config is checked against a cuBLAS fp16/fp32 reference before timing
(`FAIL` = wrong results, it is never ranked), infeasible configs are skipped
with a reason (`smem > optin`, size not divisible by the tile), and the run
ends with a ranking table.

**The knobs** (template arguments of `run_cfg<...>`), one line per config:

```
//       BM  BN  BK  WM WN  PS  GM BCH MINB
run_cfg<128,256,32, 64,64,  4,  8, 16,  1>();
```

- `BM,BN,BK` — block tile. Threads/block = `(BM/WM)*(BN/WN)*32`; SMEM/config =
  `PS*(BM*BK + BK*BN)*2` bytes (printed in the ranking).
- `WM,WN` — per-warp output tile (fragment reuse vs. register pressure).
- `PS` — `cp.async` pipeline depth. Dynamic SMEM, so it may exceed 48 KB up to
  the device's opt-in limit (printed at startup).
- `GM` — L2-grouped tile order (`0` = plain row-major; matters most at large sizes).
- `BCH` — B-tile copy width in bytes (16 = the `.cg` L1-bypass path, 8 = narrow).
- `MINB` — `__launch_bounds__` min-blocks (register cap; rarely helps).

**Suggested workflow**: run the current list as-is (it brackets the GB10
winner), then edit the `run_cfg` list in `main()` to bisect around whatever
wins on your part — one round of ~8 neighbors is usually enough to converge.
Fold the winner back into `gemm_cuda.cu` by editing the `P11_*` defines above
`k_wmma_persistent_tuned` (they map 1:1 to the template arguments; `MINB` has
no `P11_` counterpart — leave it at 1).

## Comparing the two ladders

Three cross-ladder charts (read the stored CSV/JSON of both ladders — no GPU needed):

- `charts/triton_vs_cuda_by_technique.png` (`plotting/plot_compare.py`) — grouped bars that
  pair **each optimization technique** with the stage implementing it in each
  ladder (not aligned by stage number, since CUDA spells out steps Triton fuses).
  The clearest single comparison: at fp16 tensor cores Triton's `tl.dot` is
  instantly efficient (~53 vs ~14 TFLOPS) while CUDA needs double-buffering +
  `cp.async` to catch up; CUDA's `cp.async` software pipeline (~43) actually edges
  Triton's double-buffer (~40); Triton's swizzling and autotuning then pull ahead.
- `charts/triton_vs_cuda_runtime.png` (`plotting/plot_runtime_compare.py`) — the same
  technique pairing, compared on kernel runtime instead of throughput.
- `charts/marginal_speedup.png` (`plotting/compare_stages.py`) — per-stage marginal speedup
  (each stage vs the one before) across sizes, one panel per ladder.

---

## Files

**Ladders & driver**

- `gemm_opt_triton.py` — Triton ladder: all stages, the benchmark harness, the
  Nsight Compute profiler, the sweep runner, and the CLI.
- `gemm_cuda.cu` — CUDA ladder: all hand-written kernels (through `cp.async`
  pipelining + persistent) plus the benchmark / verify / store harness.
- `run_ladders.sh` — **the driver**: benchmark either/both ladders across sizes,
  regenerate every chart, and capture per-stage `.ncu-rep` reports.

**Plotting (`plotting/`)**

- `plot_gemm.py` — reads a Triton results JSON and writes the article-style charts.
- `plot_speedup.py`, `plot_throughput.py` — per-stage speedup / throughput charts
  (shared by both ladders).
- `plot_compare.py`, `plot_runtime_compare.py`, `compare_stages.py` — the
  Triton-vs-CUDA comparison charts.

**Data & output**

- `results/` — stored results: `sweep.json` (Triton sweep), `ncu.json` (Triton
  counters), `cuda_metrics.csv`, `cuda.json`, `cuda_sweep.csv`, and `ncu/*.ncu-rep`.
- `charts/` — all PNG charts (Triton, CUDA, and comparison).
- `gemm_metrics.csv` — Triton single-size metrics (via `--csv`; includes the
  `io_mb` pure-operand-footprint column).
