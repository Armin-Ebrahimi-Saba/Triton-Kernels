// stage11_autotune.cu -- knob sweep for the stage-11 persistent cp.async GEMM.
//
// Generalizes gemm_cuda.cu's wmma_pipe_tile/the stage-11 persistent kernel into one kernel
// template so every tunable is a compile-time parameter, then benchmarks a
// grid of configs and prints them sorted:
//
//   BM,BN,BK   block tile (halves)          [ladder: 256x128x16]
//   WM,WN      per-warp output tile          [ladder: 64x32, 4x4 warp grid]
//   PS         cp.async pipeline stages      [ladder: 4, static-SMEM capped]
//              -> here SMEM is DYNAMIC (cudaFuncAttributeMaxDynamicSharedMemorySize),
//                 so PS can exceed the 48 KB static limit
//   GM         L2 tile-order group (0 = plain row-major grid-stride,
//              >0 = stage-9-style grouped super-rows)
//   BCH        B-tile cp.async chunk bytes (8 = ladder's int2 path,
//              16 = 128-bit LDGSTS with L1 bypass)
//   MINB       __launch_bounds__ min-blocks (register-pressure knob)
//
// Build: nvcc -O3 -arch=sm_121 stage11_autotune.cu -lcublas -o stage11_autotune
// Run:   ./stage11_autotune [--size 4096] [--iters 15]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>
#include <cublas_v2.h>

using namespace nvcuda;

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); exit(1);} } while(0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s=(x); if(s!=CUBLAS_STATUS_SUCCESS){ \
    fprintf(stderr,"cuBLAS error %d at %s:%d\n",(int)s,__FILE__,__LINE__); exit(1);} } while(0)

// ---------------------------------------------------------------------------
// The parameterized persistent kernel, structure identical to the shipping
// k_mma_persistent_tuned in gemm_cuda.cu: cp.async pipeline + SMEM XOR
// swizzling + ldmatrix/mma.m16n8k16 PTX, with every knob a template arg.
//
// Swizzle parameters generalize by row stride R (halves): Swizzle<3,3,log2(R)-3>
// XORs the 3 low row bits into the 16-B chunk slot -> conflict-free for any
// power-of-two BK/BN >= 16 (reproduces <3,3,4> for BN=128, <3,3,5> for BN=256).
// ---------------------------------------------------------------------------
template<int B,int M,int S>
__device__ __forceinline__ int swizzle_off(int offset){
    return offset ^ (((offset >> (M+S)) & ((1<<B)-1)) << M);   // ZZZ ^= YYY
}
__host__ __device__ constexpr int ilog2(int x){ return x<=1?0:1+ilog2(x/2); }

template<int BM,int BN,int BK,int WM,int WN,int PS,int GM,int BCH,int THREADS,int MINB>
__global__ void __launch_bounds__(THREADS,MINB)
k_tune(int M,int N,int K,const half* __restrict__ A,const half* __restrict__ B,
       float* __restrict__ C,int NTM,int NTN){
    extern __shared__ __align__(16) half smem[];
    half* As = smem;                                 // PS tiles of BM x BK
    half* Bs = smem + (size_t)PS*BM*BK;              // PS tiles of BK x BN
    const int tid=threadIdx.x, lane=tid%32, warpId=tid/32;
    constexpr int WCOLS=BN/WN;
    const int warpRow=warpId/WCOLS, warpCol=warpId%WCOLS;
    constexpr int MF=WM/16, NF=WN/8;                 // A frags x m16n8 tiles per warp
    constexpr int SA=ilog2(BK)-3, SB=ilog2(BN)-3;    // per-operand swizzle shifts
    constexpr int ACH=BM*BK/8;                       // 16-B chunks in the A tile
    constexpr int BH=BCH/2;                          // halves per B chunk
    constexpr int BCHN=BK*BN/BH;                     // B chunks in the B tile
    const int total=NTM*NTN, numK=K/BK;
    const int grp=lane/4, tig=lane%4;                // mma accumulator layout

    for(int tile=blockIdx.x; tile<total; tile+=gridDim.x){   // persistent grid-stride
        int tm,tn;
        if(GM>0){                                    // stage-9-style grouped tile order
            int nig=GM*NTN, gid=tile/nig, fm=gid*GM;
            int gs=min(NTM-fm,GM);
            tm=fm+(tile%gs); tn=(tile%nig)/gs;
        } else { tm=tile/NTN; tn=tile%NTN; }
        const int blockRow=tm*BM, blockCol=tn*BN;

        float acc[MF][NF][4];
        #pragma unroll
        for(int m=0;m<MF;m++) for(int n=0;n<NF;n++) for(int i=0;i<4;i++) acc[m][n][i]=0.0f;
        __syncthreads();                             // safe SMEM reuse across tiles

        auto copy_tile=[&](int s,int koff){          // one K-tile: global -> SMEM stage s
            #pragma unroll 4
            for(int c=tid;c<ACH;c+=THREADS){         // swizzled destinations
                int r=c/(BK/8), col=(c%(BK/8))*8;
                __pipeline_memcpy_async(&As[(size_t)s*BM*BK + swizzle_off<3,3,SA>(r*BK+col)],
                                        &A[(size_t)(blockRow+r)*K + koff+col], 16);
            }
            #pragma unroll 4
            for(int c=tid;c<BCHN;c+=THREADS){
                int r=c/(BN/BH), col=(c%(BN/BH))*BH;
                __pipeline_memcpy_async(&Bs[(size_t)s*BK*BN + swizzle_off<3,3,SB>(r*BN+col)],
                                        &B[(size_t)(koff+r)*N + blockCol+col], BCH);
            }
            __pipeline_commit();
        };
        #pragma unroll
        for(int s=0;s<PS-1;s++) if(s<numK) copy_tile(s, s*BK);   // prime the pipeline

        for(int k=0;k<numK;k++){
            int keep=numK-1-k; if(keep>PS-2) keep=PS-2;
            __pipeline_wait_prior(keep);             // tile k's copy has landed
            __syncthreads();
            int cs=k%PS;
            #pragma unroll
            for(int kk=0;kk<BK;kk+=16){              // consume the staged tile
                uint32_t a[MF][4], b[NF][2];
                #pragma unroll
                for(int m=0;m<MF;m++){
                    int r=warpRow*WM+m*16+(lane%16), ch=kk+(lane/16)*8;
                    uint32_t sa=(uint32_t)__cvta_generic_to_shared(
                        &As[(size_t)cs*BM*BK + swizzle_off<3,3,SA>(r*BK+ch)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(a[m][0]),"=r"(a[m][1]),"=r"(a[m][2]),"=r"(a[m][3]) : "r"(sa));
                }
                #pragma unroll
                for(int p=0;p<NF/2;p++){
                    int kr=kk+(lane%16), nc=warpCol*WN+p*16+(lane/16)*8;
                    uint32_t sb=(uint32_t)__cvta_generic_to_shared(
                        &Bs[(size_t)cs*BK*BN + swizzle_off<3,3,SB>(kr*BN+nc)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b[2*p][0]),"=r"(b[2*p][1]),"=r"(b[2*p+1][0]),"=r"(b[2*p+1][1]) : "r"(sb));
                }
                #pragma unroll
                for(int m=0;m<MF;m++)
                    #pragma unroll
                    for(int n=0;n<NF;n++)
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[m][n][0]),"+f"(acc[m][n][1]),"+f"(acc[m][n][2]),"+f"(acc[m][n][3])
                            : "r"(a[m][0]),"r"(a[m][1]),"r"(a[m][2]),"r"(a[m][3]),
                              "r"(b[n][0]),"r"(b[n][1]));
            }
            __syncthreads();                         // done reading stage cs
            int f=k+PS-1;
            if(f<numK) copy_tile(f%PS, f*BK);
        }
        #pragma unroll
        for(int m=0;m<MF;m++)
            #pragma unroll
            for(int n=0;n<NF;n++){
                int row=blockRow+warpRow*WM+m*16+grp, col=blockCol+warpCol*WN+n*8+tig*2;
                *reinterpret_cast<float2*>(&C[(size_t)row*N+col])     = make_float2(acc[m][n][0],acc[m][n][1]);
                *reinterpret_cast<float2*>(&C[(size_t)(row+8)*N+col]) = make_float2(acc[m][n][2],acc[m][n][3]);
            }
    }
}

// ---------------------------------------------------------------------------
// Host harness
// ---------------------------------------------------------------------------
struct Row { std::string name; float ms; double tflops; float err; int smemKB, threads; };

static int g_size=4096, g_iters=15, g_warmup=3, g_sms=0;
static size_t g_smem_optin=0;
static half *dA,*dB; static float *dC; static std::vector<float> h_ref;
static std::vector<Row> rows;

static float frob_err(const float*dc,size_t n){
    static std::vector<float> h; h.resize(n);
    CUDA_CHECK(cudaMemcpy(h.data(),dc,n*sizeof(float),cudaMemcpyDeviceToHost));
    double num=0,den=0;
    for(size_t i=0;i<n;i++){ double d=(double)h[i]-h_ref[i]; num+=d*d; den+=(double)h_ref[i]*h_ref[i]; }
    return (float)sqrt(num/(den+1e-30));
}

template<int BM,int BN,int BK,int WM,int WN,int PS,int GM,int BCH,int MINB>
static void run_cfg(){
    constexpr int THREADS=(BM/WM)*(BN/WN)*32;
    char name[128];
    snprintf(name,sizeof name,"%dx%dx%d w%dx%d ps%d gm%d b%d%s",
             BM,BN,BK,WM,WN,PS,GM,BCH,MINB>1?" minb2":"");
    size_t smem=(size_t)PS*(BM*BK+BK*BN)*sizeof(half);
    if(g_size%BM||g_size%BN||g_size%BK){ printf("  skip %-34s (size %% tile)\n",name); return; }
    if(smem>g_smem_optin){ printf("  skip %-34s (smem %zu KB > optin %zu KB)\n",name,smem/1024,g_smem_optin/1024); return; }
    auto kern=k_tune<BM,BN,BK,WM,WN,PS,GM,BCH,THREADS,MINB>;
    if(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem)!=cudaSuccess){
        printf("  skip %-34s (attr)\n",name); cudaGetLastError(); return; }
    int NTM=g_size/BM, NTN=g_size/BN;
    dim3 blk(THREADS), grd(g_sms);                   // one resident block per SM
    auto launch=[&]{ kern<<<grd,blk,smem>>>(g_size,g_size,g_size,dA,dB,dC,NTM,NTN); };
    CUDA_CHECK(cudaMemset(dC,0,(size_t)g_size*g_size*sizeof(float)));
    launch();
    if(cudaDeviceSynchronize()!=cudaSuccess){ printf("  FAIL %-34s (launch)\n",name); cudaGetLastError(); return; }
    float err=frob_err(dC,(size_t)g_size*g_size);
    if(err>2e-3f){ printf("  FAIL %-34s (rel_err %.1e)\n",name,err); return; }
    for(int i=0;i<g_warmup;i++) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for(int i=0;i<g_iters;i++) launch();
    cudaEventRecord(e1); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms=0; cudaEventElapsedTime(&ms,e0,e1); ms/=g_iters;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    double tf=2.0*g_size*(double)g_size*g_size/(ms*1e9);
    printf("  %-36s %8.3f ms %7.2f TFLOPS  err %.1e\n",name,ms,tf,err);
    rows.push_back({name,ms,tf,err,(int)(smem/1024),THREADS});
}

int main(int argc,char**argv){
    for(int i=1;i<argc;i++){
        std::string a=argv[i];
        if(a=="--size"&&i+1<argc) g_size=atoi(argv[++i]);
        else if(a=="--iters"&&i+1<argc) g_iters=atoi(argv[++i]);
    }
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    g_sms=prop.multiProcessorCount; g_smem_optin=prop.sharedMemPerBlockOptin;
    printf("GPU: %s | SMs %d | smem opt-in %zu KB | size %d^3 | iters %d\n\n",
           prop.name,g_sms,g_smem_optin/1024,g_size,g_iters);

    size_t nAB=(size_t)g_size*g_size;
    std::vector<half> hA(nAB),hB(nAB);
    std::mt19937 rng(0); std::uniform_real_distribution<float> dist(-1.0f,1.0f);
    for(auto&x:hA) x=__float2half(dist(rng));
    for(auto&x:hB) x=__float2half(dist(rng));
    CUDA_CHECK(cudaMalloc(&dA,nAB*sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dB,nAB*sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dC,nAB*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA,hA.data(),nAB*sizeof(half),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB,hB.data(),nAB*sizeof(half),cudaMemcpyHostToDevice));

    // fp16-in / fp32-acc cuBLAS reference (same numerics class as the kernels)
    cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h));
    float al=1,be=0;
    CUBLAS_CHECK(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,g_size,g_size,g_size,
        &al,dB,CUDA_R_16F,g_size,dA,CUDA_R_16F,g_size,&be,dC,CUDA_R_32F,g_size,
        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUDA_CHECK(cudaDeviceSynchronize());
    h_ref.resize(nAB);
    CUDA_CHECK(cudaMemcpy(h_ref.data(),dC,nAB*sizeof(float),cudaMemcpyDeviceToHost));

    // ---- refinement sweep around the round-1 winner -----------------------
    // Round 1 winner: 128x256x16 w64x64 ps4 gm8 b16 -> 50.26 TFLOPS.
    //            BM  BN  BK  WM WN PS GM BCH MINB
    printf("== round 4 (swizzled ldmatrix/mma kernel): around the shipping config ==\n");
    run_cfg<128,256,32, 64,64, 4, 8,16, 1>();        // = shipping stage-11 config
    run_cfg<128,256,32, 64,64, 3, 8,16, 1>();
    run_cfg<128,256,32, 64,64, 2, 8,16, 1>();
    run_cfg<128,256,32, 64,64, 4, 4,16, 1>();
    run_cfg<128,256,32, 64,64, 4,16,16, 1>();
    run_cfg<128,256,16, 64,64, 4, 8,16, 1>();        // shallower K-tile, 48 KB
    run_cfg<128,256,16, 64,64, 8, 8,16, 1>();        // ... with a deeper pipe
    run_cfg<128,256,64, 64,64, 2, 8,16, 1>();        // deeper K-tile, 96 KB
    run_cfg<256,128,32, 64,64, 4, 8,16, 1>();        // transposed
    run_cfg<128,128,32, 64,64, 4, 8,16, 1>();        // small block (128 thr)
    run_cfg<128,128,32, 64,64, 6, 8,16, 1>();
    run_cfg<128,256,32, 64,64, 4, 8, 8, 1>();        // narrow B copies

    // ---- ranking ----------------------------------------------------------
    std::sort(rows.begin(),rows.end(),[](const Row&a,const Row&b){return a.tflops>b.tflops;});
    printf("\n=== ranking (top 10) ===\n");
    printf("%-38s %9s %9s %7s %6s\n","config","ms","TFLOPS","smemKB","thr");
    for(size_t i=0;i<rows.size()&&i<10;i++)
        printf("%-38s %9.3f %9.2f %7d %6d\n",rows[i].name.c_str(),rows[i].ms,rows[i].tflops,
               rows[i].smemKB,rows[i].threads);
    cublasDestroy(h); cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}
