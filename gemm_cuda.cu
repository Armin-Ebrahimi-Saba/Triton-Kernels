// GEMM optimization ladder in raw CUDA (companion to gemm_opt_triton.py).
//
// Implements the matmul optimization progression from "Learn CUTLASS the Hard
// Way" / Simon Boehm's SGEMM series, one hand-written kernel per stage, then
// benchmarks + verifies each stage and writes the results to CSV + JSON so the
// plot script can draw the speedup ladder.
//
// Each stage keeps the previous stage's optimizations and adds one more.
//   stage 1  naive-uncoalesced   1 thread/output, consecutive threads stride rows
//   stage 2  coalesced           1 thread/output, consecutive threads span columns
//   stage 3  smem-tiling         shared-memory blocking, 32x32 tile
//   stage 4  2d-blocktiling       register tiling, 64x64 tile, 4x4 per thread
//   stage 5  vectorized           128x128 tile, 8x8 per thread, float4 loads
//   stage 6  warptiling           128x128 tile with explicit warp sub-tiles
//   stage 7  wmma-shared          fp16 WMMA tensor cores + shared-mem staging
//   stage 8  wmma-doublebuf       256x128 tile, register-prefetch double buffer
//   stage 9  wmma-swizzled        + grouped ("swizzled") block order for L2 reuse
//   stage 10 wmma-pipelined       + cp.async multi-stage software pipeline
//   stage 11 wmma-persistent      + persistent grid-stride kernel (one block/SM)
//   stage 12 cublas               cuBLAS fp16 -- the vendor reference to beat
//
// Build:  nvcc -O3 -arch=sm_121 gemm_cuda.cu -lcublas -o gemm_cuda
// Run:    ./gemm_cuda --size 4096 --csv results/cuda_metrics.csv --json results/cuda.json

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <set>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>                            // cp.async primitives (software pipelining)
#include <mma.h>
#include <cublas_v2.h>

using namespace nvcuda;

// ---- error-checking helpers ------------------------------------------------
#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); exit(1);} } while(0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s=(x); if(s!=CUBLAS_STATUS_SUCCESS){ \
    fprintf(stderr,"cuBLAS error %d at %s:%d\n",(int)s,__FILE__,__LINE__); exit(1);} } while(0)

// ===========================================================================
// Stage 1: naive, uncoalesced. Consecutive threadIdx.x -> consecutive ROW (m),
// so a warp's 32 global accesses stride by a full row (N) -> uncoalesced.
// ===========================================================================
__global__ void k_naive_uncoalesced(int M,int N,int K,const float*A,const float*B,float*C){
    int m = blockIdx.x*blockDim.x + threadIdx.x;   // row: fastest-varying thread -> strided
    int n = blockIdx.y*blockDim.y + threadIdx.y;   // column
    if(m<M && n<N){
        float acc=0.0f;
        for(int k=0;k<K;k++) acc += A[m*K+k]*B[k*N+n];   // dot product for one output
        C[m*N+n]=acc;                                    // strided store across a warp
    }
}

// ===========================================================================
// Stage 2: coalesced. Consecutive threadIdx.x -> consecutive COLUMN (n), so a
// warp reads/writes contiguous addresses -> the hardware fuses them.
// ===========================================================================
__global__ void k_coalesced(int M,int N,int K,const float*A,const float*B,float*C){
    int n = blockIdx.x*blockDim.x + threadIdx.x;   // column: fastest-varying thread -> contiguous
    int m = blockIdx.y*blockDim.y + threadIdx.y;   // row
    if(m<M && n<N){
        float acc=0.0f;
        for(int k=0;k<K;k++) acc += A[m*K+k]*B[k*N+n];   // same math, coalesced B/C access
        C[m*N+n]=acc;
    }
}

// ===========================================================================
// Stage 3: shared-memory tiling. Each block caches a BSxBS tile of A and B in
// shared memory and reuses it, cutting global traffic by BS.
// ===========================================================================
template<int BS>
__global__ void k_smem(int M,int N,int K,const float*A,const float*B,float*C){
    __shared__ float As[BS*BS];                    // A tile in shared memory
    __shared__ float Bs[BS*BS];                    // B tile in shared memory
    const int cRow=blockIdx.y, cCol=blockIdx.x;    // this block's tile coordinates
    const int tRow=threadIdx.x/BS, tCol=threadIdx.x%BS;   // thread's position in the tile
    A += cRow*BS*K;                                // advance A to this block's rows
    B += cCol*BS;                                  // advance B to this block's columns
    C += cRow*BS*N + cCol*BS;                       // advance C to this output tile
    float acc=0.0f;                                // accumulator for one output
    for(int bk=0;bk<K;bk+=BS){                      // slide the tile along K
        As[tRow*BS+tCol]=A[tRow*K+tCol];           // cooperatively load A tile (coalesced)
        Bs[tRow*BS+tCol]=B[tRow*N+tCol];           // cooperatively load B tile (coalesced)
        __syncthreads();                            // tile fully loaded
        A+=BS; B+=BS*N;                             // step source pointers to next K-tile
        for(int k=0;k<BS;k++) acc+=As[tRow*BS+k]*Bs[k*BS+tCol];   // multiply from shared mem
        __syncthreads();                            // done before overwriting the tile
    }
    C[tRow*N+tCol]=acc;                             // write the output element
}

// ===========================================================================
// Stage 4 & 5: 2D block/register tiling. Each thread computes a TMxTN micro-tile
// of outputs held in registers, amortizing shared-memory loads over more FMAs.
// ===========================================================================
template<int BM,int BN,int BK,int TM,int TN>
__global__ void k_blocktile2d(int M,int N,int K,const float*A,const float*B,float*C){
    const int cRow=blockIdx.y, cCol=blockIdx.x;    // block's output-tile coordinates
    const int threadCol=threadIdx.x%(BN/TN);       // thread's column within the tile grid
    const int threadRow=threadIdx.x/(BN/TN);       // thread's row within the tile grid
    __shared__ float As[BM*BK];                    // A block tile
    __shared__ float Bs[BK*BN];                    // B block tile
    A += cRow*BM*K;                                // A -> block rows
    B += cCol*BN;                                  // B -> block cols
    C += cRow*BM*N + cCol*BN;                       // C -> output block
    const int numThreads=(BM*BN)/(TM*TN);          // threads per block
    const int innerRowA=threadIdx.x/BK, innerColA=threadIdx.x%BK;   // A load coords
    const int strideA=numThreads/BK;               // rows advanced per load step (A)
    const int innerRowB=threadIdx.x/BN, innerColB=threadIdx.x%BN;   // B load coords
    const int strideB=numThreads/BN;               // rows advanced per load step (B)
    float threadResults[TM*TN]={0.0f};             // per-thread output micro-tile
    float regM[TM]={0.0f}, regN[TN]={0.0f};        // register operands for the outer product
    for(int bk=0;bk<K;bk+=BK){                       // slide along K
        for(int lo=0;lo<BM;lo+=strideA)            // load A tile (may take several rows/thread)
            As[(innerRowA+lo)*BK+innerColA]=A[(innerRowA+lo)*K+innerColA];
        for(int lo=0;lo<BK;lo+=strideB)            // load B tile
            Bs[(innerRowB+lo)*BN+innerColB]=B[(innerRowB+lo)*N+innerColB];
        __syncthreads();
        A+=BK; B+=BK*N;                             // advance sources
        for(int dk=0;dk<BK;dk++){                    // reduce over the tile's K
            for(int i=0;i<TM;i++) regM[i]=As[(threadRow*TM+i)*BK+dk];   // load A column into regs
            for(int i=0;i<TN;i++) regN[i]=Bs[dk*BN+threadCol*TN+i];     // load B row into regs
            for(int i=0;i<TM;i++)                    // rank-1 update of the micro-tile
                for(int j=0;j<TN;j++)
                    threadResults[i*TN+j]+=regM[i]*regN[j];
        }
        __syncthreads();
    }
    for(int i=0;i<TM;i++)                            // write the micro-tile out
        for(int j=0;j<TN;j++)
            C[(threadRow*TM+i)*N+threadCol*TN+j]=threadResults[i*TN+j];
}

// ===========================================================================
// Stage 5 (vectorized): like the 2D tile but uses 128-bit float4 loads and
// stores As transposed so the inner loop reads it contiguously.
// ===========================================================================
template<int BM,int BN,int BK,int TM,int TN>
__global__ void k_vectorized(int M,int N,int K,const float*A,const float*B,float*C){
    const int cRow=blockIdx.y, cCol=blockIdx.x;
    const int threadCol=threadIdx.x%(BN/TN);
    const int threadRow=threadIdx.x/(BN/TN);
    __shared__ float As[BM*BK];                    // stored TRANSPOSED (BK-major)
    __shared__ float Bs[BK*BN];
    A += cRow*BM*K; B += cCol*BN; C += cRow*BM*N + cCol*BN;
    const int innerRowA=threadIdx.x/(BK/4), innerColA=threadIdx.x%(BK/4);   // 4 elems/thread
    const int innerRowB=threadIdx.x/(BN/4), innerColB=threadIdx.x%(BN/4);
    float threadResults[TM*TN]={0.0f};
    float regM[TM]={0.0f}, regN[TN]={0.0f};
    for(int bk=0;bk<K;bk+=BK){
        float4 t=reinterpret_cast<const float4*>(&A[innerRowA*K+innerColA*4])[0];   // 128-bit A load
        As[(innerColA*4+0)*BM+innerRowA]=t.x;      // scatter into transposed As
        As[(innerColA*4+1)*BM+innerRowA]=t.y;
        As[(innerColA*4+2)*BM+innerRowA]=t.z;
        As[(innerColA*4+3)*BM+innerRowA]=t.w;
        reinterpret_cast<float4*>(&Bs[innerRowB*BN+innerColB*4])[0]=
            reinterpret_cast<const float4*>(&B[innerRowB*N+innerColB*4])[0];        // 128-bit B load
        __syncthreads();
        A+=BK; B+=BK*N;
        for(int dk=0;dk<BK;dk++){
            for(int i=0;i<TM;i++) regM[i]=As[dk*BM+threadRow*TM+i];   // contiguous (transposed As)
            for(int i=0;i<TN;i++) regN[i]=Bs[dk*BN+threadCol*TN+i];
            for(int i=0;i<TM;i++)
                for(int j=0;j<TN;j++)
                    threadResults[i*TN+j]+=regM[i]*regN[j];
        }
        __syncthreads();
    }
    for(int i=0;i<TM;i++)
        for(int j=0;j<TN;j+=4){                      // 128-bit stores back to C
            float4 t;
            t.x=threadResults[i*TN+j+0]; t.y=threadResults[i*TN+j+1];
            t.z=threadResults[i*TN+j+2]; t.w=threadResults[i*TN+j+3];
            reinterpret_cast<float4*>(&C[(threadRow*TM+i)*N+threadCol*TN+j])[0]=t;
        }
}

// ===========================================================================
// Stage 6: warptiling. The block tile is partitioned into per-warp sub-tiles
// (WMxWN), each warp iterating WMITERxWNITER register micro-tiles. This is the
// warp-level reuse hierarchy the article builds by hand.
// ===========================================================================
#define WARPSIZE 32
template<int BM,int BN,int BK,int WM,int WN,int WNITER,int TM,int TN,int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
k_warptiling(int M,int N,int K,const float*A,const float*B,float*C){
    const int cRow=blockIdx.y, cCol=blockIdx.x;
    const int warpIdx=threadIdx.x/WARPSIZE;         // which warp in the block
    const int warpCol=warpIdx%(BN/WN);              // warp's column sub-tile
    const int warpRow=warpIdx/(BN/WN);              // warp's row sub-tile
    const int WMITER=(WM*WN)/(WARPSIZE*TM*TN*WNITER);   // row iterations per warp
    const int WSUBM=WM/WMITER;                      // rows covered per warp iteration
    const int WSUBN=WN/WNITER;                      // cols covered per warp iteration
    const int tInWarp=threadIdx.x%WARPSIZE;         // lane within the warp
    const int tColInWarp=tInWarp%(WSUBN/TN);        // lane's column in its sub-tile
    const int tRowInWarp=tInWarp/(WSUBN/TN);        // lane's row in its sub-tile
    __shared__ float As[BM*BK];                     // transposed A tile
    __shared__ float Bs[BK*BN];
    A += cRow*BM*K; B += cCol*BN;
    C += (cRow*BM+warpRow*WM)*N + cCol*BN+warpCol*WN;   // C -> this warp's sub-tile
    const int innerRowA=threadIdx.x/(BK/4), innerColA=threadIdx.x%(BK/4);
    const int rowStrideA=(NUM_THREADS*4)/BK;
    const int innerRowB=threadIdx.x/(BN/4), innerColB=threadIdx.x%(BN/4);
    const int rowStrideB=NUM_THREADS/(BN/4);
    float threadResults[WMITER*TM*WNITER*TN]={0.0f};   // this lane's register tiles
    float regM[WMITER*TM]={0.0f}, regN[WNITER*TN]={0.0f};
    for(int bk=0;bk<K;bk+=BK){
        for(int off=0;off+rowStrideA<=BM;off+=rowStrideA){   // vectorized transposed A load
            float4 t=reinterpret_cast<const float4*>(&A[(innerRowA+off)*K+innerColA*4])[0];
            As[(innerColA*4+0)*BM+innerRowA+off]=t.x;
            As[(innerColA*4+1)*BM+innerRowA+off]=t.y;
            As[(innerColA*4+2)*BM+innerRowA+off]=t.z;
            As[(innerColA*4+3)*BM+innerRowA+off]=t.w;
        }
        for(int off=0;off+rowStrideB<=BK;off+=rowStrideB)    // vectorized B load
            reinterpret_cast<float4*>(&Bs[(innerRowB+off)*BN+innerColB*4])[0]=
                reinterpret_cast<const float4*>(&B[(innerRowB+off)*N+innerColB*4])[0];
        __syncthreads();
        for(int dk=0;dk<BK;dk++){                     // reduce over the tile's K
            for(int wsr=0;wsr<WMITER;wsr++)           // gather this lane's A operands
                for(int i=0;i<TM;i++)
                    regM[wsr*TM+i]=As[dk*BM+warpRow*WM+wsr*WSUBM+tRowInWarp*TM+i];
            for(int wsc=0;wsc<WNITER;wsc++)           // gather this lane's B operands
                for(int i=0;i<TN;i++)
                    regN[wsc*TN+i]=Bs[dk*BN+warpCol*WN+wsc*WSUBN+tColInWarp*TN+i];
            for(int wsr=0;wsr<WMITER;wsr++)           // outer-product every register tile
                for(int wsc=0;wsc<WNITER;wsc++)
                    for(int rm=0;rm<TM;rm++)
                        for(int rn=0;rn<TN;rn++)
                            threadResults[(wsr*TM+rm)*(WNITER*TN)+wsc*TN+rn]+=
                                regM[wsr*TM+rm]*regN[wsc*TN+rn];
        }
        A+=BK; B+=BK*N;
        __syncthreads();
    }
    for(int wsr=0;wsr<WMITER;wsr++)                    // write every register tile back
        for(int wsc=0;wsc<WNITER;wsc++){
            float*Ci=C+(wsr*WSUBM)*N+wsc*WSUBN;
            for(int rm=0;rm<TM;rm++)
                for(int rn=0;rn<TN;rn+=4){
                    const int idx=(wsr*TM+rm)*(WNITER*TN)+wsc*TN+rn;
                    float4 t;
                    t.x=threadResults[idx+0]; t.y=threadResults[idx+1];
                    t.z=threadResults[idx+2]; t.w=threadResults[idx+3];
                    reinterpret_cast<float4*>(&Ci[(tRowInWarp*TM+rm)*N+tColInWarp*TN+rn])[0]=t;
                }
        }
}

// ===========================================================================
// WMMA tensor-core constants: 16x16x16 fp16 inputs with an fp32 accumulator,
// shared by every tensor-core stage below.
// ===========================================================================
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// ===========================================================================
// Stage 7: WMMA with shared-memory staging + a per-warp 2x2 fragment tile. The
// block stages BMxBK / BKxBN tiles in shared memory, and each warp computes a
// 32x32 output = 2x2 grid of 16x16 fragments, so each loaded A fragment feeds
// 2 B fragments and vice-versa (the operand reuse that makes tensor cores pay).
// ===========================================================================
#define WT 32                                       // per-warp output tile (WTxWT)
template<int BM,int BN,int BK>
__global__ void k_wmma_smem(int M,int N,int K,const half*A,const half*B,float*C){
    __shared__ half As[BM*BK];                      // staged A tile
    __shared__ half Bs[BK*BN];                      // staged B tile
    const int warpId=threadIdx.x/WARPSIZE;          // warp index in the block
    const int warpsN=BN/WT;                          // warps spanning the N dimension
    const int warpRow=warpId/warpsN;                // warp's row in the warp grid
    const int warpCol=warpId%warpsN;                // warp's col in the warp grid
    const int blockRow=blockIdx.y*BM, blockCol=blockIdx.x*BN;   // block's output origin
    wmma::fragment<wmma::accumulator,WMMA_M,WMMA_N,WMMA_K,float> c[2][2];   // 2x2 accumulators
    for(int m=0;m<2;m++) for(int n=0;n<2;n++) wmma::fill_fragment(c[m][n],0.0f);
    for(int bk=0;bk<K;bk+=BK){                        // slide the staged tile along K
        for(int i=threadIdx.x;i<BM*BK;i+=blockDim.x){   // cooperatively load A tile
            int r=i/BK, cc=i%BK;
            As[i]=A[(blockRow+r)*K + bk+cc];
        }
        for(int i=threadIdx.x;i<BK*BN;i+=blockDim.x){   // cooperatively load B tile
            int r=i/BN, cc=i%BN;
            Bs[i]=B[(bk+r)*N + blockCol+cc];
        }
        __syncthreads();
        for(int kk=0;kk<BK;kk+=WMMA_K){                 // consume the staged tile
            wmma::fragment<wmma::matrix_a,WMMA_M,WMMA_N,WMMA_K,half,wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b,WMMA_M,WMMA_N,WMMA_K,half,wmma::row_major> b[2];
            for(int m=0;m<2;m++)                        // 2 A fragments (rows) for this warp
                wmma::load_matrix_sync(a[m],&As[(warpRow*WT+m*WMMA_M)*BK+kk],BK);
            for(int n=0;n<2;n++)                        // 2 B fragments (cols) for this warp
                wmma::load_matrix_sync(b[n],&Bs[kk*BN+warpCol*WT+n*WMMA_N],BN);
            for(int m=0;m<2;m++) for(int n=0;n<2;n++)   // 2x2 outer product on tensor cores
                wmma::mma_sync(c[m][n],a[m],b[n],c[m][n]);
        }
        __syncthreads();
    }
    for(int m=0;m<2;m++) for(int n=0;n<2;n++){         // write the 2x2 fragment tile
        int cRow=blockRow+warpRow*WT+m*WMMA_M, cCol=blockCol+warpCol*WT+n*WMMA_N;
        wmma::store_matrix_sync(&C[cRow*N+cCol],c[m][n],N,wmma::mem_row_major);
    }
}

// ===========================================================================
// Stage 8: double-buffered WMMA (matches the article's WMMA kernel design).
// Large 256x128 block tile, BK=16, a 4x4 warp layout where each warp computes a
// 64x32 output = 4x2 grid of 16x16 fragments, and a register-prefetch DOUBLE
// BUFFER: the next K-tile's global loads are issued into registers and overlap
// with the current tile's tensor-core math, hiding memory latency so the tensor
// cores stay busy. Two shared-memory buffers are ping-ponged across iterations.
// Global loads / shared stores are 128-bit vectorized (int4/int2), carrying
// stage 5's float4 optimization into the tensor-core path.
// ===========================================================================
#define DB_BM 256
#define DB_BN 128
#define DB_BK 16                                    // == WMMA_K, so one MMA step per tile
// SWIZZLE=false: plain 2D block->tile map (blockIdx.y=row, blockIdx.x=col).
// SWIZZLE=true : grouped ("swizzled") 1D map -- GROUP_M tile-rows are walked
//   together across all columns, so blocks running concurrently share rows of A
//   and columns of B and hit in L2 (the same reordering as the Triton stage 9).
// One output tile's worth of double-buffered WMMA GEMM, factored out so both the
// per-tile kernel (stage 8/9) and the persistent kernel (stage 11) can reuse it.
__device__ __forceinline__ void wmma_db_tile(int blockRow,int blockCol,
                 int M,int N,int K,const half*A,const half*B,float*C){
    const int BN=DB_BN, BK=DB_BK;
    __shared__ __align__(16) half As[2][DB_BM*DB_BK];   // double-buffered A tile (16B-aligned for vector loads)
    __shared__ __align__(16) half Bs[2][DB_BK*DB_BN];   // double-buffered B tile
    const int tid=threadIdx.x;
    const int warpId=tid/WARPSIZE;
    const int warpRow=warpId/(BN/32);               // 4x4 warp grid: warp's row (0..3)
    const int warpCol=warpId%(BN/32);               // warp's col (0..3)
    // Vectorized (128-bit) load geometry, carrying stage 5's float4 optimization
    // into the tensor-core path: each thread moves one contiguous 16-byte (8-half)
    // A chunk and one 8-byte (4-half) B chunk per K-tile (same layout as the
    // cp.async kernel), so the global loads and shared stores are vector ops.
    const int aRow=tid/2,  aCol=(tid%2)*8;          // this thread's 8-half A chunk
    const int bRow=tid/32, bCol=(tid%32)*4;         // this thread's 4-half B chunk
    int4 rA; int2 rB;                               // one vector register each (prefetched next tile)
    wmma::fragment<wmma::accumulator,WMMA_M,WMMA_N,WMMA_K,float> c[4][2];   // 4x2 accumulators
    #pragma unroll
    for(int m=0;m<4;m++) for(int n=0;n<2;n++) wmma::fill_fragment(c[m][n],0.0f);
    __syncthreads();                                 // safe reuse of shared mem in the persistent loop

    // ---- preload the first K-tile (global -> registers -> shared buffer 0) ----
    rA = *reinterpret_cast<const int4*>(&A[(blockRow+aRow)*K + aCol]);       // 16B vector load
    rB = *reinterpret_cast<const int2*>(&B[bRow*N + blockCol + bCol]);       // 8B vector load
    *reinterpret_cast<int4*>(&As[0][aRow*BK + aCol]) = rA;                   // 16B vector store
    *reinterpret_cast<int2*>(&Bs[0][bRow*BN + bCol]) = rB;
    __syncthreads();

    int cur=0;                                       // which shared buffer holds the current tile
    for(int bk=0;bk<K;bk+=BK){
        const int nextbk=bk+BK; const bool hasNext=nextbk<K;
        if(hasNext){                                 // prefetch next tile into registers (in flight during MMA)
            rA = *reinterpret_cast<const int4*>(&A[(blockRow+aRow)*K + nextbk + aCol]);
            rB = *reinterpret_cast<const int2*>(&B[(nextbk+bRow)*N + blockCol + bCol]);
        }
        // ---- tensor-core math on the current shared buffer ----
        wmma::fragment<wmma::matrix_a,WMMA_M,WMMA_N,WMMA_K,half,wmma::row_major> a[4];
        wmma::fragment<wmma::matrix_b,WMMA_M,WMMA_N,WMMA_K,half,wmma::row_major> b[2];
        #pragma unroll
        for(int m=0;m<4;m++) wmma::load_matrix_sync(a[m],&As[cur][(warpRow*64+m*16)*BK],BK);   // 4 row fragments
        #pragma unroll
        for(int n=0;n<2;n++) wmma::load_matrix_sync(b[n],&Bs[cur][warpCol*32+n*16],BN);        // 2 col fragments
        #pragma unroll
        for(int m=0;m<4;m++) for(int n=0;n<2;n++)    // 4x2 outer product on the tensor cores
            wmma::mma_sync(c[m][n],a[m],b[n],c[m][n]);
        __syncthreads();                             // done reading buffer[cur]
        if(hasNext){                                 // publish the prefetched tile into the other buffer
            cur^=1;
            *reinterpret_cast<int4*>(&As[cur][aRow*BK + aCol]) = rA;
            *reinterpret_cast<int2*>(&Bs[cur][bRow*BN + bCol]) = rB;
            __syncthreads();                         // buffer[cur] ready for next iteration
        }
    }
    #pragma unroll
    for(int m=0;m<4;m++) for(int n=0;n<2;n++){        // write the 4x2 fragment tile out
        int cRow=blockRow+warpRow*64+m*16, cCol=blockCol+warpCol*32+n*16;
        wmma::store_matrix_sync(&C[cRow*N+cCol],c[m][n],N,wmma::mem_row_major);
    }
}

template<bool SWIZZLE>
__global__ void __launch_bounds__(512)
k_wmma_doublebuf(int M,int N,int K,const half*A,const half*B,float*C,
                 int GROUP_M,int NTM,int NTN){
    int tile_m, tile_n;                             // this block's output-tile coordinates
    if(SWIZZLE){                                     // grouped L2-friendly ordering (1D grid)
        int pid=blockIdx.x;                         // flat block index
        int num_in_group=GROUP_M*NTN;               // blocks per GROUP_M-tall band
        int group_id=pid/num_in_group;              // which band
        int first_m=group_id*GROUP_M;               // first tile-row of the band
        int gsize=min(NTM-first_m,GROUP_M);         // band height (clamped at the edge)
        tile_m=first_m+(pid%gsize);                 // row walks fastest within the band
        tile_n=(pid%num_in_group)/gsize;            // then column
    } else {                                        // plain row-major block map (2D grid)
        tile_m=blockIdx.y; tile_n=blockIdx.x;
    }
    wmma_db_tile(tile_m*DB_BM, tile_n*DB_BN, M,N,K,A,B,C);   // one tile
}

// ===========================================================================
// Stage 10: software-pipelined WMMA via cp.async. Instead of the register-
// prefetch double buffer, this stages PIPE_STAGES K-tiles in shared memory
// through *asynchronous* global->shared copies (cp.async), keeping several
// tiles in flight so the copies of future tiles overlap the tensor-core math of
// the current one -- a deeper, truly-async version of double buffering.
//
// One output tile's worth, factored out so BOTH the per-tile kernel (stage 10)
// and the persistent kernel (stage 11) reuse the exact same cp.async pipeline --
// the persistent stage is thus cumulative: persistent + software pipelining.
// ===========================================================================
#define PIPE_STAGES 3
__device__ __forceinline__ void wmma_pipe_tile(int blockRow,int blockCol,
                 int M,int N,int K,const half*A,const half*B,float*C){
    const int BN=DB_BN, BK=DB_BK;                   // 256 x 128 tile, BK=16
    __shared__ half As[PIPE_STAGES][DB_BM*DB_BK];   // circular buffer of A tiles
    __shared__ half Bs[PIPE_STAGES][DB_BK*DB_BN];   // circular buffer of B tiles
    const int tid=threadIdx.x;
    const int warpId=tid/WARPSIZE;
    const int warpRow=warpId/(BN/32);               // 4x4 warp grid
    const int warpCol=warpId%(BN/32);
    const int aRow=tid/2,  aCol=(tid%2)*8;          // this thread's 16-byte (8-half) A chunk
    const int bRow=tid/32, bCol=(tid%32)*4;         // this thread's 8-byte (4-half) B chunk
    wmma::fragment<wmma::accumulator,WMMA_M,WMMA_N,WMMA_K,float> c[4][2];
    #pragma unroll
    for(int m=0;m<4;m++) for(int n=0;n<2;n++) wmma::fill_fragment(c[m][n],0.0f);
    __syncthreads();                                 // safe shared reuse across tiles (persistent loop)

    const int numK=K/BK;                             // number of K-tiles
    // ---- prime the pipeline: issue PIPE_STAGES-1 async tile copies ----
    #pragma unroll
    for(int s=0;s<PIPE_STAGES-1;s++){
        int koff=s*BK;
        __pipeline_memcpy_async(&As[s][aRow*BK+aCol], &A[(blockRow+aRow)*K+koff+aCol], 16);   // 8 halves
        __pipeline_memcpy_async(&Bs[s][bRow*BN+bCol], &B[(koff+bRow)*N+blockCol+bCol], 8);    // 4 halves
        __pipeline_commit();                         // group these copies as one pipeline stage
    }
    for(int k=0;k<numK;k++){
        // Wait until only the FUTURE tiles remain in flight, so tile k is done.
        // Near the tail we prefetch fewer, so the count must shrink or wait_prior
        // would return early and let us read tile k before its copy landed.
        int keep = numK-1-k; if(keep > PIPE_STAGES-2) keep = PIPE_STAGES-2;
        __pipeline_wait_prior(keep);                 // block until tile k's copy has landed
        __syncthreads();
        int cs=k%PIPE_STAGES;                        // shared buffer holding tile k
        wmma::fragment<wmma::matrix_a,WMMA_M,WMMA_N,WMMA_K,half,wmma::row_major> a[4];
        wmma::fragment<wmma::matrix_b,WMMA_M,WMMA_N,WMMA_K,half,wmma::row_major> b[2];
        #pragma unroll
        for(int m=0;m<4;m++) wmma::load_matrix_sync(a[m],&As[cs][(warpRow*64+m*16)*BK],BK);
        #pragma unroll
        for(int n=0;n<2;n++) wmma::load_matrix_sync(b[n],&Bs[cs][warpCol*32+n*16],BN);
        #pragma unroll
        for(int m=0;m<4;m++) for(int n=0;n<2;n++)
            wmma::mma_sync(c[m][n],a[m],b[n],c[m][n]);
        __syncthreads();                             // done reading buffer cs before it's refilled
        int f=k+(PIPE_STAGES-1);                     // tile to prefetch now
        if(f<numK){
            int st=f%PIPE_STAGES, koff=f*BK;
            __pipeline_memcpy_async(&As[st][aRow*BK+aCol], &A[(blockRow+aRow)*K+koff+aCol], 16);
            __pipeline_memcpy_async(&Bs[st][bRow*BN+bCol], &B[(koff+bRow)*N+blockCol+bCol], 8);
            __pipeline_commit();
        }
    }
    // k=numK-1 waited with keep=0, so all cp.async are drained here -> the shared
    // buffers are free for the next tile in the persistent grid-stride loop.
    #pragma unroll
    for(int m=0;m<4;m++) for(int n=0;n<2;n++){
        int cRow=blockRow+warpRow*64+m*16, cCol=blockCol+warpCol*32+n*16;
        wmma::store_matrix_sync(&C[cRow*N+cCol],c[m][n],N,wmma::mem_row_major);
    }
}

__global__ void __launch_bounds__(512)
k_wmma_pipelined(int M,int N,int K,const half*A,const half*B,float*C){
    wmma_pipe_tile(blockIdx.y*DB_BM, blockIdx.x*DB_BN, M,N,K,A,B,C);   // one tile per block
}

// ===========================================================================
// Stage 11: persistent kernel. Launch exactly gridDim = (#SMs) blocks -- one
// resident block per SM -- and have each block walk MANY output tiles via a
// grid-stride loop, instead of one short-lived block per tile. This amortizes
// launch/scheduling overhead and keeps each block's weights/pipeline warm.
// Cumulative: each tile is computed with the stage-11 cp.async software pipeline.
// ===========================================================================
__global__ void __launch_bounds__(512)
k_wmma_persistent(int M,int N,int K,const half*A,const half*B,float*C,int NTM,int NTN){
    const int total=NTM*NTN;                         // number of output tiles
    for(int tile=blockIdx.x; tile<total; tile+=gridDim.x){   // grid-stride over tiles
        int tm=tile/NTN, tn=tile%NTN;               // tile row / col
        wmma_pipe_tile(tm*DB_BM, tn*DB_BN, M,N,K,A,B,C);   // one tile, software-pipelined
    }
}

// ---------------------------------------------------------------------------
// Host-side benchmark harness.
// ---------------------------------------------------------------------------
struct Result {                                     // one row of measured metrics
    int id; std::string name, dtype; int size;
    float ms, tflops, rel_err;
};

static int g_iters=20;                              // timed iterations per stage
static int g_warmup=3;                              // untimed warmup iterations
static std::set<int> g_stages;                      // selected stage ids (empty = all)
static bool g_profile=false;                        // profiling mode: 1 clean launch, skip reference/checks
static bool run_this(int id){ return g_stages.empty()||g_stages.count(id); }   // is this stage selected?

// Time a kernel via CUDA events, averaged over g_iters, and return avg ms.
template<typename F>
static float time_kernel(F launch,int iters){
    cudaEvent_t evStart,evStop; CUDA_CHECK(cudaEventCreate(&evStart)); CUDA_CHECK(cudaEventCreate(&evStop));
    for(int i=0;i<g_warmup;i++) launch();            // warmup (fill caches, JIT, clocks)
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(evStart));            // start timer
    for(int i=0;i<iters;i++) launch();               // timed region
    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));
    float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,evStart,evStop));
    CUDA_CHECK(cudaEventDestroy(evStart)); CUDA_CHECK(cudaEventDestroy(evStop));
    return ms/iters;                                 // average per launch
}

// Frobenius-norm relative error of d_C vs the fp32 reference h_ref:
// ||C - ref||_F / ||ref||_F. Robust to individual near-zero elements (unlike a
// max-elementwise ratio, which explodes on cancellation with random inputs).
static float rel_error(const float*d_C,const std::vector<float>&h_ref,int n){
    std::vector<float> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(),d_C,n*sizeof(float),cudaMemcpyDeviceToHost));
    double num=0.0, den=0.0;                          // ||diff||^2 and ||ref||^2
    for(int i=0;i<n;i++){
        double d=(double)h[i]-(double)h_ref[i];
        num+=d*d; den+=(double)h_ref[i]*(double)h_ref[i];
    }
    return (float)sqrt(num/(den+1e-30));              // relative Frobenius error
}

int main(int argc,char**argv){
    int size=4096;                                   // square problem size M=N=K
    int naive_max=1024;                              // cap the two O(1)/thread naive stages
    std::string csv_path, json_path;
    for(int i=1;i<argc;i++){                          // tiny arg parser
        std::string a=argv[i];
        if(a=="--size"&&i+1<argc) size=atoi(argv[++i]);
        else if(a=="--csv"&&i+1<argc) csv_path=argv[++i];
        else if(a=="--json"&&i+1<argc) json_path=argv[++i];
        else if(a=="--naive-max"&&i+1<argc) naive_max=atoi(argv[++i]);
        else if(a=="--iters"&&i+1<argc) g_iters=atoi(argv[++i]);
        else if(a=="--warmup"&&i+1<argc) g_warmup=atoi(argv[++i]);
        else if(a=="--profile") g_profile=true;                       // single clean launch, no reference/checks
        else if(a=="--stages"&&i+1<argc){                             // comma-separated stage ids (or "all")
            std::string s=argv[++i];
            if(s!="all"){ size_t p=0; while(p<s.size()){ size_t c=s.find(',',p);
                std::string tok=s.substr(p,c==std::string::npos?c:c-p);
                if(!tok.empty()) g_stages.insert(atoi(tok.c_str()));
                if(c==std::string::npos) break; p=c+1; } }
        }
    }
    if(size%128!=0){ fprintf(stderr,"--size must be a multiple of 128\n"); return 1; }

    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    printf("GPU: %s  |  size M=N=K=%d\n\n",prop.name,size);

    // ---- allocate the largest problem once (fp32 + fp16 copies) -----------
    int Mx=size, Nx=size, Kx=size;
    size_t nA=(size_t)Mx*Kx, nB=(size_t)Kx*Nx, nC=(size_t)Mx*Nx;
    std::vector<float> hA(nA), hB(nB);
    std::mt19937 rng(0); std::uniform_real_distribution<float> dist(-1.0f,1.0f);
    for(auto&x:hA) x=dist(rng);                      // random A
    for(auto&x:hB) x=dist(rng);                      // random B

    float *dA,*dB,*dC,*dCref;                         // fp32 device buffers
    half  *dAh,*dBh;                                  // fp16 device inputs
    CUDA_CHECK(cudaMalloc(&dA,nA*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB,nB*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC,nC*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dCref,nC*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dAh,nA*sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dBh,nB*sizeof(half)));
    CUDA_CHECK(cudaMemcpy(dA,hA.data(),nA*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB,hB.data(),nB*sizeof(float),cudaMemcpyHostToDevice));
    { // build the fp16 input copies on the host, then upload
        std::vector<half> tA(nA),tB(nB);
        for(size_t i=0;i<nA;i++) tA[i]=__float2half(hA[i]);
        for(size_t i=0;i<nB;i++) tB[i]=__float2half(hB[i]);
        CUDA_CHECK(cudaMemcpy(dAh,tA.data(),nA*sizeof(half),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBh,tB.data(),nB*sizeof(half),cudaMemcpyHostToDevice));
    }

    // In --profile mode we do exactly one clean kernel launch per selected stage
    // (for Nsight Compute) and skip the reference GEMM + correctness checks, so
    // the profiled stage kernel is the only meaningful launch ncu sees. cuBLAS is
    // only needed when the reference runs or stage 12 (cublas) is selected.
    bool need_cublas = !g_profile || run_this(12);
    cublasHandle_t handle=nullptr; if(need_cublas) CUBLAS_CHECK(cublasCreate(&handle));
    float alpha=1.0f, beta=0.0f;

    // ---- fp32 reference via cuBLAS (pedantic: no TF32) --------------------
    // Row-major C=A*B  <=>  column-major C^T = B^T*A^T, so pass B,A swapped.
    std::vector<float> h_ref(g_profile?0:nC);
    if(!g_profile){
        CUBLAS_CHECK(cublasSetMathMode(handle,CUBLAS_PEDANTIC_MATH));
        CUBLAS_CHECK(cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,Nx,Mx,Kx,
                                 &alpha,dB,Nx,dA,Kx,&beta,dCref,Nx));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ref.data(),dCref,nC*sizeof(float),cudaMemcpyDeviceToHost));
    }
    // rel-error wrapper: skipped (returns 0) in profile mode where h_ref is empty.
    auto RE=[&](const float*dc,const std::vector<float>&ref,int n){ return g_profile?0.0f:rel_error(dc,ref,n); };

    std::vector<Result> results;
    auto flops=[&](int m,int n,int k,float ms){ return 2.0*m*n*k/(ms*1e9); };   // -> TFLOPS

    // The two naive stages are capped at naive_max, where they reinterpret dA/dB
    // as S x S matrices (leading dim S) -- NOT a submatrix of the full problem.
    // So they need their own fp32 reference computed at exactly that size.
    int Sn=std::min(size,naive_max);
    std::vector<float> h_ref_naive;
    if(g_profile){
        /* profile mode: no reference/checks */
    } else if(Sn==size){
        h_ref_naive=h_ref;                            // same size -> reuse the full reference
    } else {
        CUBLAS_CHECK(cublasSetMathMode(handle,CUBLAS_PEDANTIC_MATH));
        CUBLAS_CHECK(cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,Sn,Sn,Sn,
                                 &alpha,dB,Sn,dA,Sn,&beta,dCref,Sn));   // C=A*B on S x S reinterpretation
        CUDA_CHECK(cudaDeviceSynchronize());
        h_ref_naive.resize((size_t)Sn*Sn);
        CUDA_CHECK(cudaMemcpy(h_ref_naive.data(),dCref,(size_t)Sn*Sn*sizeof(float),cudaMemcpyDeviceToHost));
    }

    // ======================= run each stage ================================
    // Every stage is gated on run_this(id) so --stages can select a subset (and
    // --profile can isolate one stage for Nsight Compute).
    // Stage 1: naive uncoalesced (capped at naive_max, fewer iters -- it's slow)
    if(run_this(1)){
        int S=Sn; int it=std::max(3,g_iters/4);
        dim3 blk(32,32), grd((S+31)/32,(S+31)/32);
        CUDA_CHECK(cudaMemset(dC,0,(size_t)S*S*sizeof(float)));
        float ms=time_kernel([&]{ k_naive_uncoalesced<<<grd,blk>>>(S,S,S,dA,dB,dC); },it);
        results.push_back({1,"naive-uncoalesced","fp32",S,ms,(float)flops(S,S,S,ms),
                           RE(dC,h_ref_naive,S*S)});
    }
    // Stage 2: coalesced (capped at naive_max)
    if(run_this(2)){
        int S=Sn; int it=std::max(3,g_iters/4);
        dim3 blk(32,32), grd((S+31)/32,(S+31)/32);
        CUDA_CHECK(cudaMemset(dC,0,(size_t)S*S*sizeof(float)));
        float ms=time_kernel([&]{ k_coalesced<<<grd,blk>>>(S,S,S,dA,dB,dC); },it);
        results.push_back({2,"coalesced","fp32",S,ms,(float)flops(S,S,S,ms),
                           RE(dC,h_ref_naive,S*S)});
    }
    // Stage 3: shared-memory tiling (32x32)
    if(run_this(3)){
        const int BS=32; dim3 blk(BS*BS), grd(size/BS,size/BS);
        float ms=time_kernel([&]{ k_smem<BS><<<grd,blk>>>(size,size,size,dA,dB,dC); },g_iters);
        results.push_back({3,"smem-tiling","fp32",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }
    // Stage 4: 2D block/register tiling (64x64, 4x4/thread)
    if(run_this(4)){
        const int BM=64,BN=64,BK=8,TM=4,TN=4; dim3 blk((BM*BN)/(TM*TN)), grd(size/BN,size/BM);
        float ms=time_kernel([&]{ k_blocktile2d<BM,BN,BK,TM,TN><<<grd,blk>>>(size,size,size,dA,dB,dC); },g_iters);
        results.push_back({4,"2d-blocktiling","fp32",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }
    // Stage 5: vectorized (128x128, 8x8/thread, float4)
    if(run_this(5)){
        const int BM=128,BN=128,BK=8,TM=8,TN=8; dim3 blk((BM*BN)/(TM*TN)), grd(size/BN,size/BM);
        float ms=time_kernel([&]{ k_vectorized<BM,BN,BK,TM,TN><<<grd,blk>>>(size,size,size,dA,dB,dC); },g_iters);
        results.push_back({5,"vectorized","fp32",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }
    // Stage 6: warptiling (128x128, per-warp 64x64 sub-tiles)
    if(run_this(6)){
        const int BM=128,BN=128,BK=16,WM=64,WN=64,WNITER=4,TM=8,TN=4,NT=128;
        dim3 blk(NT), grd(size/BN,size/BM);
        float ms=time_kernel([&]{ k_warptiling<BM,BN,BK,WM,WN,WNITER,TM,TN,NT><<<grd,blk>>>(size,size,size,dA,dB,dC); },g_iters);
        results.push_back({6,"warptiling","fp32",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }
    // Stage 7: WMMA tensor cores with shared-memory staging (64x64 block tile).
    // This is the FIRST tensor-core stage: it keeps the shared-mem tiling from
    // stages 3-6 (cumulative) and each warp computes a 2x2 fragment tile.
    if(run_this(7)){
        const int BM=64,BN=64,BK=32; int warps=(BM/WT)*(BN/WT);   // 2x2 warp grid -> 4 warps
        dim3 blk(warps*WARPSIZE), grd(size/BN,size/BM);
        float ms=time_kernel([&]{ k_wmma_smem<BM,BN,BK><<<grd,blk>>>(size,size,size,dAh,dBh,dC); },g_iters);
        results.push_back({7,"wmma-shared","fp16",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }
    // Stage 8: double-buffered WMMA (large tile, register-prefetch double buffer)
    // Requires size divisible by the 256x128 block tile; skip otherwise.
    int NTM=size/DB_BM, NTN=size/DB_BN;              // tile counts along M and N
    if(run_this(8) && size%DB_BM==0 && size%DB_BN==0){
        dim3 blk(512), grd(NTN,NTM);                 // plain 2D block->tile map
        float ms=time_kernel([&]{ k_wmma_doublebuf<false><<<grd,blk>>>(size,size,size,dAh,dBh,dC,0,NTM,NTN); },g_iters);
        results.push_back({8,"wmma-doublebuf","fp16",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }
    // Stage 9: swizzled double-buffered WMMA (grouped block order for L2 reuse)
    if(run_this(9) && size%DB_BM==0 && size%DB_BN==0){
        dim3 blk(512), grd(NTM*NTN);                 // 1D grid; kernel swizzles pid -> tile
        float ms=time_kernel([&]{ k_wmma_doublebuf<true><<<grd,blk>>>(size,size,size,dAh,dBh,dC,8,NTM,NTN); },g_iters);
        results.push_back({9,"wmma-swizzled","fp16",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }
    // Stage 10: software-pipelined WMMA via cp.async (multi-stage shared prefetch)
    if(run_this(10) && size%DB_BM==0 && size%DB_BN==0){
        dim3 blk(512), grd(NTN,NTM);                 // same 2D tile map as stage 8
        float ms=time_kernel([&]{ k_wmma_pipelined<<<grd,blk>>>(size,size,size,dAh,dBh,dC); },g_iters);
        results.push_back({10,"wmma-pipelined","fp16",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }
    // Stage 11: persistent kernel (gridDim = #SMs, grid-stride loop over tiles)
    if(run_this(11) && size%DB_BM==0 && size%DB_BN==0){
        dim3 blk(512), grd(prop.multiProcessorCount); // one resident block per SM
        float ms=time_kernel([&]{ k_wmma_persistent<<<grd,blk>>>(size,size,size,dAh,dBh,dC,NTM,NTN); },g_iters);
        results.push_back({11,"wmma-persistent","fp16",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }
    // Stage 12: cuBLAS fp16 reference (inputs fp16, fp32 accumulate)
    if(run_this(12)){
        CUBLAS_CHECK(cublasSetMathMode(handle,CUBLAS_DEFAULT_MATH));   // allow tensor cores
        float a=1.0f,b=0.0f;
        auto launch=[&]{ cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,Nx,Mx,Kx,
                            &a,dBh,CUDA_R_16F,Nx,dAh,CUDA_R_16F,Kx,&b,dC,CUDA_R_32F,Nx,
                            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP); };
        float ms=time_kernel([&]{ launch(); },g_iters);
        results.push_back({12,"cublas","fp16",size,ms,(float)flops(size,size,size,ms),
                           RE(dC,h_ref,nC)});
    }

    // ======================= report ========================================
    if(results.empty()){ printf("no stages selected/run.\n"); if(handle) cublasDestroy(handle);
        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dCref); cudaFree(dAh); cudaFree(dBh); return 0; }
    float base=results[0].tflops, top=results.back().tflops;   // stage-1 baseline, cuBLAS reference
    printf("  # %-18s %-5s %6s %10s %9s %9s %8s %10s\n","stage","dt","size","ms","TFLOPS","xNaive","%cuBLAS","rel_err");
    printf("  ------------------------------------------------------------------------------------------\n");
    for(auto&r:results)
        printf(" %2d %-18s %-5s %6d %10.3f %9.2f %8.1fx %7.1f%% %10.1e\n",
               r.id,r.name.c_str(),r.dtype.c_str(),r.size,r.ms,r.tflops,r.tflops/base,100.0*r.tflops/top,r.rel_err);
    // best hand-written kernel (everything except the cuBLAS reference) vs cuBLAS
    float best_kernel=0; const char*best_name="";
    for(size_t i=0;i+1<results.size();i++) if(results[i].tflops>best_kernel){ best_kernel=results[i].tflops; best_name=results[i].name.c_str(); }
    printf("\n  best hand-written kernel: %s @ %.1f TFLOPS = %.1f%% of cuBLAS\n",best_name,best_kernel,100.0*best_kernel/top);

    // ---- CSV --------------------------------------------------------------
    if(!csv_path.empty()){
        FILE*f=fopen(csv_path.c_str(),"w");
        fprintf(f,"id,name,dtype,size,ms,tflops,xnaive,pct_cublas,rel_err\n");
        for(auto&r:results)
            fprintf(f,"%d,%s,%s,%d,%.6f,%.6f,%.4f,%.4f,%.3e\n",
                    r.id,r.name.c_str(),r.dtype.c_str(),r.size,r.ms,r.tflops,
                    r.tflops/base,100.0*r.tflops/top,r.rel_err);
        fclose(f); printf("wrote %s\n",csv_path.c_str());
    }
    // ---- JSON -------------------------------------------------------------
    if(!json_path.empty()){
        FILE*f=fopen(json_path.c_str(),"w");
        fprintf(f,"{\n  \"gpu\": \"%s\",\n  \"size\": %d,\n  \"runs\": [\n",prop.name,size);
        for(size_t i=0;i<results.size();i++){
            auto&r=results[i];
            fprintf(f,"    {\"id\": %d, \"name\": \"%s\", \"dtype\": \"%s\", \"size\": %d, "
                      "\"ms\": %.6f, \"tflops\": %.6f, \"xnaive\": %.4f, \"pct_cublas\": %.4f, \"rel_err\": %.3e}%s\n",
                    r.id,r.name.c_str(),r.dtype.c_str(),r.size,r.ms,r.tflops,
                    r.tflops/base,100.0*r.tflops/top,r.rel_err,i+1<results.size()?",":"");
        }
        fprintf(f,"  ]\n}\n"); fclose(f); printf("wrote %s\n",json_path.c_str());
    }

    if(handle) cublasDestroy(handle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dCref); cudaFree(dAh); cudaFree(dBh);
    return 0;
}
