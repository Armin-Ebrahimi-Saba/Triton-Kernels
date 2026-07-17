# Build file for the CUDA side of the GEMM ladder experiments.
#
#   make            build gemm_cuda (the 13-stage ladder + cuBLAS baseline)
#   make all        build gemm_cuda and stage11_autotune
#   make ARCH=sm_90 target another GPU (default sm_121 = GB10)
#   make NVCC=/usr/local/cuda-13.0/bin/nvcc   pick a specific toolkit
#   make clean      remove the binaries
#
# Flags mirror run_ladders.sh: -lineinfo keeps the SASS->CUDA line mapping
# so ncu source pages resolve; cuBLAS is linked for the baseline stage.

ARCH ?= sm_121

# Prefer nvcc on PATH, else fall back to the standard install locations.
NVCC ?= $(shell command -v nvcc 2>/dev/null || ls /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc 2>/dev/null | head -1)

NVCCFLAGS ?= -O3 -lineinfo -arch=$(ARCH)
LDLIBS    ?= -lcublas

.PHONY: default all clean check-nvcc
default: gemm_cuda
all: gemm_cuda stage11_autotune

check-nvcc:
	@test -n "$(NVCC)" || { echo "nvcc not found. Add CUDA to PATH or set NVCC (e.g. make NVCC=/usr/local/cuda-13.0/bin/nvcc)."; exit 1; }

gemm_cuda: gemm_cuda.cu | check-nvcc
	$(NVCC) $(NVCCFLAGS) $< $(LDLIBS) -o $@

stage11_autotune: stage11_autotune.cu | check-nvcc
	$(NVCC) $(NVCCFLAGS) $< $(LDLIBS) -o $@

clean:
	rm -f gemm_cuda stage11_autotune
