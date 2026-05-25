// b30_v5: faithful port of gau-nernst's matmul_v5 (2-SM cluster MMA,
// warp-spec TMA/MMA, 3D TMA, no persistent grid).
//
// Behaviour matches the upstream kernel exactly except for the profiler
// hook being stripped (DO_PROFILE always false).
//
// API: takes A (M, K) and B (N, K) row-major.  The Python wrapper does
// `B.t().contiguous()` once and caches it.

#include "_gn_common.cuh"

using namespace gn;

#ifndef LB_MIN_BLOCKS
#define LB_MIN_BLOCKS 1
#endif

constexpr int NUM_WARPS = 4;
constexpr int TB_SIZE   = NUM_WARPS * GN_WARP_SIZE;
constexpr int BLOCK_M   = 128;
constexpr int MMA_K     = 16;


template <int BLOCK_N, int BLOCK_K, int CTA_GROUP, int NUM_STAGES>
__device__ __forceinline__ void b30_v5_impl(
    const CUtensorMap* A_tmap_p,
    const CUtensorMap* B_tmap_p,
    __nv_bfloat16* C_ptr,
    int M, int N, int K
) {
    const CUtensorMap& A_tmap = *A_tmap_p;
    const CUtensorMap& B_tmap = *B_tmap_p;

    const int tid     = threadIdx.x;
    const int bid     = blockIdx.x;
    const int warp_id = tid / GN_WARP_SIZE;

    const int grid_n  = N / BLOCK_N;

    // bid must run along M-mode first so that .cta_group::2 works correctly.
    constexpr int GROUP_M = 2;
    const int bid_m = bid / (grid_n * GROUP_M) * GROUP_M + (bid % GROUP_M);
    const int bid_n = (bid / GROUP_M) % grid_n;

    const int off_m = bid_m * BLOCK_M;
    const int off_n = bid_n * BLOCK_N;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = (int)__cvta_generic_to_shared(smem_ptr);
    constexpr int A_size = BLOCK_M * BLOCK_K * sizeof(__nv_bfloat16);
    constexpr int B_size = (BLOCK_N / CTA_GROUP) * BLOCK_K * sizeof(__nv_bfloat16);

    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ uint64_t mbars[NUM_STAGES * 2 + 1];
    __shared__ int      tmem_addr[1];
    const int tma_mbar_addr      = (int)__cvta_generic_to_shared(mbars);
    const int mma_mbar_addr      = tma_mbar_addr + NUM_STAGES * 8;
    const int mainloop_mbar_addr = mma_mbar_addr + NUM_STAGES * 8;

    if (warp_id == 0 && elect_sync()) {
        for (int i = 0; i < NUM_STAGES; i++) {
            mbarrier_init(tma_mbar_addr + i * 8, CTA_GROUP);   // both CTAs report TMA
            mbarrier_init(mma_mbar_addr + i * 8, 1);            // CTA0 multicasts MMA done
        }
        mbarrier_init(mainloop_mbar_addr, 1);
        asm volatile("fence.mbarrier_init.release.cluster;");
    } else if (warp_id == 1) {
        const int addr = (int)__cvta_generic_to_shared(tmem_addr);
        tcgen05_alloc<CTA_GROUP>(addr, BLOCK_N);
    }

    if constexpr (CTA_GROUP > 1) {
        asm volatile("barrier.cluster.arrive.release.aligned;");
        asm volatile("barrier.cluster.wait.acquire.aligned;");
    } else {
        __syncthreads();
    }
    const int taddr = tmem_addr[0];

    int phase = 0;

    constexpr int MMA_M = BLOCK_M * CTA_GROUP;
    constexpr uint32_t i_desc =
        (1U << 4U) | (1U << 7U) | (1U << 10U) |
        ((uint32_t)BLOCK_N >> 3U << 17U) |
        ((uint32_t)MMA_M   >> 4U << 24U);

    auto do_load = [&](int iter_k) {
        const int stage_id = iter_k % NUM_STAGES;
        mbarrier_wait(mma_mbar_addr + stage_id * 8, phase ^ 1);
        if (stage_id == NUM_STAGES - 1) phase ^= 1;

        const int mbar_addr = (tma_mbar_addr + stage_id * 8) & 0xFEFFFFFF;
        const int A_smem = smem + stage_id * (A_size + B_size);
        const int B_smem = A_smem + A_size;

        const int off_k = iter_k * BLOCK_K;
        tma_3d_g2s<CTA_GROUP>(A_smem, &A_tmap, 0, off_m, off_k / 64, mbar_addr);
        tma_3d_g2s<CTA_GROUP>(B_smem, &B_tmap, 0, off_n + cta_rank * (BLOCK_N / CTA_GROUP), off_k / 64, mbar_addr);
        mbarrier_arrive_expect_tx(mbar_addr, A_size + B_size);
    };

    auto do_compute = [&](int iter_k) {
        const int stage_id = iter_k % NUM_STAGES;
        mbarrier_wait(tma_mbar_addr + stage_id * 8, phase);
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (stage_id == NUM_STAGES - 1) phase ^= 1;

        const int A_smem = smem + stage_id * (A_size + B_size);
        const int B_smem = A_smem + A_size;

        auto make_desc = [](int addr) -> uint64_t {
            constexpr uint64_t SBO = 8 * 128;
            return desc_encode(addr) | (desc_encode(SBO) << 32ULL)
                 | (1ULL << 46ULL) | (2ULL << 61ULL);
        };

        // first k tile with enable_d = (iter_k != 0)
        tcgen05_mma_f16<CTA_GROUP>(taddr, make_desc(A_smem), make_desc(B_smem), i_desc, iter_k);
        for (int k2 = 1; k2 < 64 / MMA_K; k2++) {
            uint64_t a_desc = make_desc(A_smem + k2 * 32);
            uint64_t b_desc = make_desc(B_smem + k2 * 32);
            tcgen05_mma_f16<CTA_GROUP>(taddr, a_desc, b_desc, i_desc, 1);
        }
        for (int k1 = 1; k1 < BLOCK_K / 64; k1++)
            for (int k2 = 0; k2 < 64 / MMA_K; k2++) {
                uint64_t a_desc = make_desc(A_smem + k1 * BLOCK_M * 128 + k2 * 32);
                uint64_t b_desc = make_desc(B_smem + k1 * (BLOCK_N / CTA_GROUP) * 128 + k2 * 32);
                tcgen05_mma_f16<CTA_GROUP>(taddr, a_desc, b_desc, i_desc, 1);
            }
        constexpr int16_t cta_mask = (1 << CTA_GROUP) - 1;
        tcgen05_commit_mcast<CTA_GROUP>(mma_mbar_addr + stage_id * 8, cta_mask);
    };

    const int num_iters = K / BLOCK_K;
    if (warp_id == 0 && elect_sync()) {
        for (int iter_k = 0; iter_k < num_iters; iter_k++)
            do_load(iter_k);
    } else if (cta_rank == 0 && warp_id == 1 && elect_sync()) {
        for (int iter_k = 0; iter_k < num_iters; iter_k++)
            do_compute(iter_k);
        constexpr int16_t cta_mask = (1 << CTA_GROUP) - 1;
        tcgen05_commit_mcast<CTA_GROUP>(mainloop_mbar_addr, cta_mask);
    }
    __syncthreads();
    mbarrier_wait(mainloop_mbar_addr, 0);

    asm volatile("tcgen05.fence::after_thread_sync;");

    // Epilogue: TMEM → GMEM strided writes (uncoalesced, same as upstream v5).
    for (int n = 0; n < BLOCK_N / 8; n++) {
        float tmp[8];
        const int addr = taddr + ((cta_rank * 128 + warp_id * 32) << 16) + (n * 8);
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                    : "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3]),
                      "=f"(tmp[4]), "=f"(tmp[5]), "=f"(tmp[6]), "=f"(tmp[7])
                    : "r"(addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;");

        __nv_bfloat162 out[4];
        for (int i = 0; i < 4; i++)
            out[i] = __floats2bfloat162_rn(tmp[i * 2], tmp[i * 2 + 1]);

        __nv_bfloat16* out_ptr = C_ptr + (off_m + tid) * N + (off_n + n * 8);
        *reinterpret_cast<int4*>(out_ptr) = *reinterpret_cast<int4*>(out);
    }
    __syncthreads();
    if (warp_id == 0) tcgen05_dealloc<CTA_GROUP>(taddr, BLOCK_N);
}


#define MAKE_LAUNCHER(BN_, BK_, CG_, NS_)                                       \
extern "C" __global__ __cluster_dims__(CG_, 1, 1) __launch_bounds__(TB_SIZE)    \
void matmul_b30_v5_bn##BN_##_bk##BK_##_cg##CG_##_ns##NS_(                       \
    const __grid_constant__ CUtensorMap A_tmap,                                 \
    const __grid_constant__ CUtensorMap B_tmap,                                 \
    __nv_bfloat16* C_ptr, int M, int N, int K)                                  \
{                                                                                \
    b30_v5_impl<BN_, BK_, CG_, NS_>(&A_tmap, &B_tmap, C_ptr, M, N, K);           \
}

// Match upstream default: BN=256, BK=64, CTA_GROUP=2, NS=7.
MAKE_LAUNCHER(256, 64, 2, 7)
MAKE_LAUNCHER(256, 64, 2, 6)
MAKE_LAUNCHER(256, 64, 2, 5)
MAKE_LAUNCHER(256, 64, 2, 4)
MAKE_LAUNCHER(256, 128, 2, 4)
MAKE_LAUNCHER(256, 128, 2, 3)

#undef MAKE_LAUNCHER
