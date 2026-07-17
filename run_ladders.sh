#!/usr/bin/env bash
# =============================================================================
# run_ladders.sh -- one driver for both GEMM optimization ladders.
#
# Benchmarks the Triton and/or CUDA ladder across one or more matrix sizes,
# (re)generates every chart in charts/, and can capture a Nsight Compute
# .ncu-rep report for each selected stage. See --help for all arguments.
#
# Examples:
#   ./run_ladders.sh                      # both ladders, default sizes, all charts
#   ./run_ladders.sh --lang cuda          # only the CUDA ladder
#   ./run_ladders.sh --sizes 1024,4096    # sweep just these two sizes
#   ./run_ladders.sh --stages 7,9,11      # only these stages (partial charts)
#   ./run_ladders.sh --ncu --lang cuda    # + one .ncu-rep per CUDA stage
#   ./run_ladders.sh --ncu --stages 11 --ncu-size 2048   # profile just stage 11
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")"                                    # run from the repo root

# ---- defaults ---------------------------------------------------------------
LANG_SEL="both"                # cuda | triton | both
SIZES="512,1024,2048,4096"     # sweep sizes (comma-separated)
STAGES="all"                   # stage ids to run/profile, or "all"
SUMMARY_SIZE=""                # size for single-size metrics & most charts (default: largest in SIZES)
ITERS=""                       # timed iterations per stage (empty -> harness default)
DO_PLOTS=1                     # 1 -> regenerate charts
DO_CLEAN=0                     # 1 -> wipe cached sweep results before running
DO_NCU=0                       # 1 -> capture .ncu-rep per stage
NCU_SET="full"                 # ncu section set (basic|full|detailed|roofline|...)
NCU_DIR="results/ncu"          # where .ncu-rep files go
NCU_SIZE=""                    # matrix size for ncu profiling (default: SUMMARY_SIZE)
ARCH="sm_121"                  # nvcc target arch (GB10). change for other GPUs.

usage(){ cat <<'EOF'
run_ladders.sh -- one driver for both GEMM optimization ladders.

Benchmarks the Triton and/or CUDA ladder across one or more matrix sizes,
(re)generates every chart in charts/, and can capture a Nsight Compute
.ncu-rep report for each selected stage.

Examples:
  ./run_ladders.sh                      # both ladders, default sizes, all charts
  ./run_ladders.sh --lang cuda          # only the CUDA ladder
  ./run_ladders.sh --sizes 1024,4096    # sweep just these two sizes
  ./run_ladders.sh --stages 7,9,11      # only these stages (partial charts)
  ./run_ladders.sh --ncu --lang cuda    # + one .ncu-rep per CUDA stage
  ./run_ladders.sh --ncu --stages 11 --ncu-size 2048   # profile just stage 11

Arguments:
  --lang {cuda|triton|both}  Which ladder(s) to run.                 (default both)
  --sizes LIST               Comma-separated square sizes to sweep.  (default 512,1024,2048,4096)
  --stages LIST              Comma-separated stage ids, or "all".    (default all)
                             Applies to benchmarking AND ncu. A subset yields
                             partial charts (only the chosen stages appear).
  --summary-size N           Size used for the single-size metric CSVs and most
                             charts.                                 (default: largest of --sizes)
  --iters N                  Timed iterations per stage.             (default: harness default)
  --no-plots                 Skip chart generation.
  --clean                    Wipe cached sweep results (per-size CSVs, sweep.json,
                             cuda_sweep.csv) before running. Without it, new sizes
                             ACCUMULATE onto previously stored ones.
  --ncu                      Capture a Nsight Compute .ncu-rep for every selected
                             stage of every selected ladder (into --ncu-dir).
  --ncu-set NAME             ncu section set: basic|full|detailed|roofline|...  (default full)
  --ncu-size N               Matrix size for ncu profiling.          (default: --summary-size)
  --ncu-dir DIR              Output directory for .ncu-rep files.    (default results/ncu)
  --arch ARCH                nvcc -arch for the CUDA build.          (default sm_121)
  -h, --help                 Show this help.

Outputs:
  gemm_metrics.csv           Triton single-size metrics (feeds the Triton charts)
  results/sweep.json         Triton multi-size sweep    (feeds plot_gemm.py)
  results/cuda_metrics.csv   CUDA single-size metrics   (feeds the CUDA charts)
  results/cuda_sweep.csv     CUDA multi-size sweep      (feeds compare_stages.py)
  results/cuda_<N>.csv       CUDA per-size metrics
  results/ncu/*.ncu-rep      Nsight Compute reports (with --ncu) -- open in `ncu-ui`
  charts/*.png               All ladder + comparison charts
EOF
}

# ---- parse args -------------------------------------------------------------
while [ $# -gt 0 ]; do
  case "$1" in
    --lang)         LANG_SEL="$2"; shift 2;;
    --sizes)        SIZES="$2"; shift 2;;
    --stages)       STAGES="$2"; shift 2;;
    --summary-size) SUMMARY_SIZE="$2"; shift 2;;
    --iters)        ITERS="$2"; shift 2;;
    --no-plots)     DO_PLOTS=0; shift;;
    --clean)        DO_CLEAN=1; shift;;
    --ncu)          DO_NCU=1; shift;;
    --ncu-set)      NCU_SET="$2"; shift 2;;
    --ncu-size)     NCU_SIZE="$2"; shift 2;;
    --ncu-dir)      NCU_DIR="$2"; shift 2;;
    --arch)         ARCH="$2"; shift 2;;
    -h|--help)      usage; exit 0;;
    *) echo "unknown argument: $1" >&2; usage; exit 1;;
  esac
done

case "$LANG_SEL" in cuda|triton|both) ;; *) echo "--lang must be cuda|triton|both" >&2; exit 1;; esac
DO_CUDA=0; DO_TRITON=0
[ "$LANG_SEL" = cuda ]   && DO_CUDA=1
[ "$LANG_SEL" = triton ] && DO_TRITON=1
[ "$LANG_SEL" = both ]   && { DO_CUDA=1; DO_TRITON=1; }

# largest size = default summary/ncu size
LAST_SIZE="${SIZES##*,}"
[ -z "$SUMMARY_SIZE" ] && SUMMARY_SIZE="$LAST_SIZE"
[ -z "$NCU_SIZE" ] && NCU_SIZE="$SUMMARY_SIZE"

# stage args for each harness (empty means "all" -> use --all / no filter)
TRITON_STAGE_ARG=(); CUDA_STAGE_ARG=()
if [ "$STAGES" != "all" ]; then
  TRITON_STAGE_ARG=(--stages "$STAGES")
  CUDA_STAGE_ARG=(--stages "$STAGES")
fi
ITERS_TRITON=(); ITERS_CUDA=()
[ -n "$ITERS" ] && { ITERS_CUDA=(--iters "$ITERS"); }   # (Triton harness has no --iters; do_bench auto-tunes)

mkdir -p results charts
[ -f .venv/bin/activate ] && source .venv/bin/activate

# Resolve nvcc: prefer PATH, else the standard CUDA install locations. A
# non-login shell (some IDE terminals) may not have CUDA on PATH even when it's
# installed, so fall back to /usr/local/cuda*/bin and prepend that to PATH (so
# nvcc's own toolchain -- cicc, ptxas -- is found too). Override with $NVCC.
NVCC="${NVCC:-$(command -v nvcc || true)}"
if [ -z "$NVCC" ]; then
  for c in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
    [ -x "$c" ] && { NVCC="$c"; break; }
  done
fi
[ -n "$NVCC" ] && export PATH="$(dirname "$NVCC"):$PATH"

# Only the Nsight Compute capture needs root. When the script is run under sudo
# (e.g. `sudo ./run_ladders.sh --ncu ...`), run everything else -- the Triton
# benchmark and all the plotting -- as the invoking user via `asuser`, using
# their PATH (venv) and HOME. Running matplotlib/torch as root otherwise fails or
# writes root-owned files; this is why a sudo'd run could finish with no charts.
asuser() {
  if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
    sudo -u "$SUDO_USER" -H env "PATH=$PATH" "$@"
  else
    "$@"
  fi
}

# --clean: start from scratch (drop every cached sweep artifact). Without it,
# results ACCUMULATE -- the sweep files are rebuilt from every per-size artifact
# on disk, so running new sizes adds to (never replaces) the earlier ones.
if [ "$DO_CLEAN" = 1 ]; then
  echo "cleaning cached sweep results ..."
  rm -f results/cuda_[0-9]*.csv results/cuda_sweep.csv results/sweep.json
fi

echo "=============================================================="
echo " lang=$LANG_SEL  sizes=$SIZES  stages=$STAGES  summary=$SUMMARY_SIZE"
echo " plots=$DO_PLOTS  clean=$DO_CLEAN  ncu=$DO_NCU (set=$NCU_SET size=$NCU_SIZE dir=$NCU_DIR)"
echo "=============================================================="

# ============================================================================
# 1. BENCHMARK
# ============================================================================
if [ "$DO_TRITON" = 1 ]; then
  echo; echo "### Triton: single-size metrics (size=$SUMMARY_SIZE) ###"
  if [ ${#TRITON_STAGE_ARG[@]} -eq 0 ]; then
    asuser python gemm_opt_triton.py --all --size "$SUMMARY_SIZE" --csv gemm_metrics.csv
  else
    asuser python gemm_opt_triton.py "${TRITON_STAGE_ARG[@]}" --size "$SUMMARY_SIZE" --csv gemm_metrics.csv
  fi
  echo; echo "### Triton: sweep (sizes=$SIZES) ###"
  # --accumulate merges this run into the existing sweep.json (union by
  # stage+size; this run wins on collisions), so new sizes add to previously
  # stored ones. --clean wipes sweep.json first for a fresh start.
  asuser python gemm_opt_triton.py --sweep --sizes "$SIZES" "${TRITON_STAGE_ARG[@]}" --out results/sweep.json --accumulate
fi

if [ "$DO_CUDA" = 1 ]; then
  echo; echo "### CUDA: build (arch=$ARCH) ###"
  [ -n "$NVCC" ] || { echo "nvcc not found. Add CUDA to PATH or set \$NVCC (e.g. NVCC=/usr/local/cuda-13.0/bin/nvcc)." >&2; exit 1; }
  # -lineinfo keeps the SASS->CUDA line mapping so ncu can show Source/SASS
  # side by side. It does not affect codegen, so timings stay comparable.
  "$NVCC" -O3 -lineinfo -arch="$ARCH" gemm_cuda.cu -lcublas -o gemm_cuda || { echo "nvcc build failed" >&2; exit 1; }

  echo; echo "### CUDA: per-size sweep (sizes=$SIZES) ###"
  IFS=',' read -ra SZ <<< "$SIZES"
  first_iter=1
  for s in "${SZ[@]}"; do
    # GB10 is a low-power integrated part that throttles under sustained load, so
    # let it cool between sizes for more reproducible fp16 numbers ($CUDA_COOLDOWN, default 15s).
    [ "$first_iter" = 1 ] || sleep "${CUDA_COOLDOWN:-15}"
    first_iter=0
    echo "-- CUDA size $s --"
    ./gemm_cuda --size "$s" "${CUDA_STAGE_ARG[@]}" "${ITERS_CUDA[@]}" --csv "results/cuda_${s}.csv"
  done
  # Rebuild the sweep CSV from ALL per-size CSVs on disk (sorted by size), not
  # just this run's -- so previously benchmarked sizes accumulate. --clean wipes
  # them first for a fresh start. (while-read on a sorted list is immune to IFS
  # word-splitting surprises.)
  hdr_done=0
  : > results/cuda_sweep.csv
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    if [ "$hdr_done" = 0 ]; then head -1 "$f" > results/cuda_sweep.csv; hdr_done=1; fi
    tail -n +2 "$f" >> results/cuda_sweep.csv
  done < <(ls results/cuda_[0-9]*.csv 2>/dev/null | grep -E '/cuda_[0-9]+\.csv$' | sort -t_ -k2 -n)
  # the summary-size run is the canonical single-size metrics file
  cp "results/cuda_${SUMMARY_SIZE}.csv" results/cuda_metrics.csv 2>/dev/null || \
    ./gemm_cuda --size "$SUMMARY_SIZE" "${CUDA_STAGE_ARG[@]}" "${ITERS_CUDA[@]}" --csv results/cuda_metrics.csv
fi

# ============================================================================
# 2. CHARTS  (each gated on the input data actually existing)
# ============================================================================
if [ "$DO_PLOTS" = 1 ]; then
  echo; echo "### Charts ###"
  S="$SUMMARY_SIZE"
  # -- Triton-only charts
  if [ -f gemm_metrics.csv ]; then
    asuser python plotting/plot_speedup.py --in gemm_metrics.csv --out charts/speedup_by_stage.png \
      --title "Triton GEMM optimization ladder: cumulative speedup over naive  (NVIDIA GB10, ${S}³)"
  fi
  if [ -f results/sweep.json ]; then
    asuser python plotting/plot_gemm.py --in results/sweep.json --outdir charts --size "$S"   # throughput/pct/bandwidth/per_stage/ncu
  fi
  # -- CUDA-only charts
  if [ -f results/cuda_metrics.csv ]; then
    asuser python plotting/plot_speedup.py --in results/cuda_metrics.csv --out charts/cuda_speedup_by_stage.png \
      --title "CUDA GEMM optimization ladder: cumulative speedup over naive  (NVIDIA GB10, ${S}³)"
    asuser python plotting/plot_throughput.py --in results/cuda_metrics.csv --out charts/cuda_throughput_by_stage.png \
      --title "CUDA GEMM ladder: throughput by stage  (NVIDIA GB10, ${S}³)"
  fi
  # -- cross-ladder charts (need both ladders' data)
  if [ -f gemm_metrics.csv ] && [ -f results/cuda_metrics.csv ]; then
    asuser python plotting/plot_compare.py --triton gemm_metrics.csv --cuda results/cuda_metrics.csv \
      --out charts/triton_vs_cuda_by_technique.png
    asuser python plotting/plot_runtime_compare.py --triton gemm_metrics.csv --cuda results/cuda_metrics.csv \
      --out charts/triton_vs_cuda_runtime.png
  fi
  if [ -f results/sweep.json ] && [ -f results/cuda_sweep.csv ]; then
    asuser python plotting/compare_stages.py --triton results/sweep.json --cuda results/cuda_sweep.csv \
      --out charts/marginal_speedup.png
  fi
  echo "charts written to charts/"
fi

# ============================================================================
# 3. NSIGHT COMPUTE  (.ncu-rep per selected stage per selected ladder)
# ============================================================================
if [ "$DO_NCU" = 1 ]; then
  echo; echo "### Nsight Compute (.ncu-rep, set=$NCU_SET, size=$NCU_SIZE) ###"
  NCU_BIN="${NCU:-$(command -v ncu || echo /usr/local/cuda/bin/ncu)}"
  [ -x "$NCU_BIN" ] || { echo "ncu not found (set \$NCU)" >&2; exit 1; }
  mkdir -p "$NCU_DIR"

  # expand "all" into concrete id lists (Triton 1..12, CUDA 1..13)
  triton_ids(){ if [ "$STAGES" = all ]; then seq 1 12; else echo "${STAGES//,/ }"; fi; }
  cuda_ids(){   if [ "$STAGES" = all ]; then seq 1 12; else echo "${STAGES//,/ }"; fi; }
  ncu_fail=0

  if [ "$DO_CUDA" = 1 ]; then
    [ -x ./gemm_cuda ] || "$NVCC" -O3 -lineinfo -arch="$ARCH" gemm_cuda.cu -lcublas -o gemm_cuda
    for id in $(cuda_ids); do
      out="$NCU_DIR/cuda_stage$(printf '%02d' "$id")"
      echo "-- ncu CUDA stage $id -> ${out}.ncu-rep --"
      # --profile makes the harness do ONE clean launch and skip the reference,
      # so the stage kernel is the only launch ncu captures.
      # --import-source yes bakes gemm_cuda.cu into the report, so the Source
      # page still resolves if the .ncu-rep is opened elsewhere.
      "$NCU_BIN" --set "$NCU_SET" --import-source yes -f -o "$out" \
        ./gemm_cuda --size "$NCU_SIZE" --stages "$id" --profile --warmup 0 --iters 1 \
        || { echo "   (ncu failed for CUDA stage $id)"; ncu_fail=1; }
    done
  fi

  if [ "$DO_TRITON" = 1 ]; then
    for id in $(triton_ids); do
      out="$NCU_DIR/triton_stage$(printf '%02d' "$id")"
      echo "-- ncu Triton stage $id -> ${out}.ncu-rep --"
      # The Triton harness marks its single profiled launch with an NVTX range
      # ("gemm_profile"); --nvtx-include isolates it from compile/autotune launches.
      "$NCU_BIN" --set "$NCU_SET" --import-source yes -f --nvtx --nvtx-include "gemm_profile/" -o "$out" \
        python gemm_opt_triton.py --_profile_kernel "$id" --size "$NCU_SIZE" \
        || { echo "   (ncu failed for Triton stage $id)"; ncu_fail=1; }
    done
  fi

  if [ "$ncu_fail" = 1 ]; then
    echo
    echo "Some ncu runs failed. The usual cause is GPU performance-counter"
    echo "permission. Re-run with sudo, or enable non-admin profiling:"
    echo "  https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm"
  fi
  echo "reports in $NCU_DIR/ (open with: ncu-ui $NCU_DIR/<file>.ncu-rep)"
fi

# Hand any root-created artifacts (the nvcc build, CUDA CSVs, ncu reports) back to
# the invoking user, so a later non-sudo run can overwrite them without EACCES.
if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
  chown -R "$SUDO_USER" results charts 2>/dev/null || true
  [ -e gemm_cuda ] && chown "$SUDO_USER" gemm_cuda 2>/dev/null || true
fi

echo; echo "done."
