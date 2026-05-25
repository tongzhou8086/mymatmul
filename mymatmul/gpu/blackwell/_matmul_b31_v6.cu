// b31_v6: port of gau-nernst's matmul_v6.
//
// v6 = v5 + persistent grid (148 CTAs = 1 per SM) + double-buffered TMEM
// accumulator + 4 dedicated epilogue warps (6 warps total).  Profiler
// stripped.
//
// API: takes A (M, K) and B (N, K) row-major.  Python wrapper transposes
// from PyTorch's (K, N) once and caches.

#include "_gn_common.cuh"

using namespace gn;

#ifndef LB_MIN_BLOCKS
#define LB_MIN_BLOCKS 1
#endif

// 1 TMA warp + 1 MMA warp + 4 epilogue warps = 6 warps.
constexpr int NUM_WARPS = 6;
constexpr int TB_SIZE   = NUM_WARPS * GN_WARP_SIZE;
constexpr int BLOCK_M   = 128;
constexpr int MMA_K     = 16;


template <int BLOCK_N, int BLOCK_K, int CTA_GROUP, int NUM_STAGES>
__device__ __forceinline__ void b31_v6_impl(
    const CUtensorMap* A_tmap_p,
    const CUtensorMap* B_tmap_p,
    __nv_bfloat16* C_ptr,
    int M, int N, int K
) {
    const CUtensorMap& A_tmap = *A_tmap_p;
    const CUtensorMap& B_tmap = *B_tmap_p;

    const int tid      = threadIdx.x;
    const int bid      = blockIdx.x;
    const int num_bids = gridDim.x;
    const int warp_id  = tid / GN_WARP_SIZE;
    const int lane_id  = tid % GN_WARP_SIZE;

    const int grid_m = M / BLOCK_M;
    const int grid_n = N / BLOCK_N;
    const int num_tiles = grid_m * grid_n;
    const int num_iters = K / BLOCK_K;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    extern __shared__ __align__(1024) char smem_ptr[];
    const int smem = (int)__cvta_generic_to_shared(smem_ptr);
    constexpr int A_size = BLOCK_M * BLOCK_K * sizeof(__nv_bfloat16);
    constexpr int B_size = (BLOCK_N / CTA_GROUP) * BLOCK_K * sizeof(__nv_bfloat16);

    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ uint64_t mbars[NUM_STAGES * 2 + 4];
    __shared__ int      tmem_addr[1];
    const int tma_mbar_addr      = (int)__cvta_generic_to_shared(mbars);
    const int mma_mbar_addr      = tma_mbar_addr + NUM_STAGES * 8;
    const int mainloop_mbar_addr = mma_mbar_addr + NUM_STAGES * 8;
    const int epilogue_mbar_addr = mainloop_mbar_addr + 2 * 8;

    if (warp_id == 0 && elect_sync()) {
        for (int i = 0; i < NUM_STAGES; i++) {
            mbarrier_init(tma_mbar_addr + i * 8, CTA_GROUP);
            mbarrier_init(mma_mbar_addr + i * 8, 1);
        }
        for (int i = 0; i < 2; i++) {
            mbarrier_init(mainloop_mbar_addr + i * 8, 1);
            mbarrier_init(epilogue_mbar_addr + i * 8, 4 * CTA_GROUP);
        }
        asm volatile("fence.mbarrier_init.release.cluster;");
    } else if (warp_id == 1) {
        static_assert(BLOCK_N * 2 <= 512, "TMEM double-buffer fits in 512 cols");
        const int addr = (int)__cvta_generic_to_shared(tmem_addr);
        tcgen05_alloc<CTA_GROUP>(addr, BLOCK_N * 2);
    }

    if constexpr (CTA_GROUP > 1) {
        asm volatile("barrier.cluster.arrive.release.aligned;");
        asm volatile("barrier.cluster.wait.acquire.aligned;");
    } else {
        __syncthreads();
    }
    const int taddr = tmem_addr[0];

    constexpr int MMA_M = BLOCK_M * CTA_GROUP;
    constexpr uint32_t i_desc =
        (1U << 4U) | (1U << 7U) | (1U << 10U) |
        ((uint32_t)BLOCK_N >> 3U << 17U) |
        ((uint32_t)MMA_M   >> 4U << 24U);

    auto make_desc = [](int addr) -> uint64_t {
        constexpr uint64_t SBO = 8 * 128;
        return desc_encode(addr) | (desc_encode(SBO) << 32ULL)
             | (1ULL << 46ULL) | (2ULL << 61ULL);
    };

    auto compute_bid_m = [&](int b) {
        constexpr int GROUP_M = 2;
        return b / (grid_n * GROUP_M) * GROUP_M + (b % GROUP_M);
    };
    auto compute_bid_n = [&](int b) {
        constexpr int GROUP_M = 2;
        return (b / GROUP_M) % grid_n;
    };

    if (warp_id == 0 && elect_sync()) {
        // TMA warp
        int tma_stage = 0;
        int mma_phase = 1;
        for (int this_bid = bid; this_bid < num_tiles; this_bid += num_bids) {
            const int bid_m = compute_bid_m(this_bid);
            const int bid_n = compute_bid_n(this_bid);
            for (int iter_k = 0; iter_k < num_iters; iter_k++) {
                mbarrier_wait(mma_mbar_addr + tma_stage * 8, mma_phase);
                const int mbar_addr = (tma_mbar_addr + tma_stage * 8) & 0xFEFFFFFF;
                const int A_smem = smem + tma_stage * (A_size + B_size);
                const int B_smem = A_smem + A_size;
                const int off_m = bid_m * BLOCK_M;
                const int off_n = bid_n * BLOCK_N + cta_rank * (BLOCK_N / CTA_GROUP);
                const int off_k = iter_k * BLOCK_K;
                tma_3d_g2s<CTA_GROUP>(A_smem, &A_tmap, 0, off_m, off_k / 64, mbar_addr);
                tma_3d_g2s<CTA_GROUP>(B_smem, &B_tmap, 0, off_n, off_k / 64, mbar_addr);
                mbarrier_arrive_expect_tx(mbar_addr, A_size + B_size);

                tma_stage = (tma_stage + 1) % NUM_STAGES;
                if (tma_stage == 0) mma_phase ^= 1;
            }
        }
    } else if (cta_rank == 0 && warp_id == 1 && elect_sync()) {
        // MMA warp (only CTA 0 issues MMA; data flows from both CTAs)
        int tma_stage = 0;
        int tma_phase = 0;
        int mainloop_stage = 0;
        int epilogue_phase = 1;
        constexpr int16_t cta_mask = (1 << CTA_GROUP) - 1;

        for (int this_bid = bid; this_bid < num_tiles; this_bid += num_bids) {
            mbarrier_wait(epilogue_mbar_addr + mainloop_stage * 8, epilogue_phase);

            for (int iter_k = 0; iter_k < num_iters; iter_k++) {
                mbarrier_wait(tma_mbar_addr + tma_stage * 8, tma_phase);
                asm volatile("tcgen05.fence::after_thread_sync;");

                const int A_smem = smem + tma_stage * (A_size + B_size);
                const int B_smem = A_smem + A_size;
                const int tmem = taddr + mainloop_stage * BLOCK_N;

                tcgen05_mma_f16<CTA_GROUP>(tmem, make_desc(A_smem), make_desc(B_smem), i_desc, iter_k);
                for (int k2 = 1; k2 < 64 / MMA_K; k2++) {
                    uint64_t a = make_desc(A_smem + k2 * 32);
                    uint64_t b = make_desc(B_smem + k2 * 32);
                    tcgen05_mma_f16<CTA_GROUP>(tmem, a, b, i_desc, 1);
                }
                for (int k1 = 1; k1 < BLOCK_K / 64; k1++)
                    for (int k2 = 0; k2 < 64 / MMA_K; k2++) {
                        uint64_t a = make_desc(A_smem + k1 * BLOCK_M * 128 + k2 * 32);
                        uint64_t b = make_desc(B_smem + k1 * (BLOCK_N / CTA_GROUP) * 128 + k2 * 32);
                        tcgen05_mma_f16<CTA_GROUP>(tmem, a, b, i_desc, 1);
                    }
                tcgen05_commit_mcast<CTA_GROUP>(mma_mbar_addr + tma_stage * 8, cta_mask);

                tma_stage = (tma_stage + 1) % NUM_STAGES;
                if (tma_stage == 0) tma_phase ^= 1;
            }
            tcgen05_commit_mcast<CTA_GROUP>(mainloop_mbar_addr + mainloop_stage * 8, cta_mask);
            mainloop_stage = (mainloop_stage + 1) % 2;
            if (mainloop_stage == 0) epilogue_phase ^= 1;
        }
    } else if (warp_id >= 2) {
        // Epilogue warps (warp 2..5)
        int mainloop_stage = 0;
        int mainloop_phase = 0;
        const int ep_warp = warp_id % 4;   // 2→2, 3→3, 4→0, 5→1
        const int ep_tid  = ep_warp * GN_WARP_SIZE + lane_id;

        for (int this_bid = bid; this_bid < num_tiles; this_bid += num_bids) {
            mbarrier_wait(mainloop_mbar_addr + mainloop_stage * 8, mainloop_phase);
            asm volatile("tcgen05.fence::after_thread_sync;");

            const int bid_m = compute_bid_m(this_bid);
            const int bid_n = compute_bid_n(this_bid);

            for (int n = 0; n < BLOCK_N / 8; n++) {
                float tmp[8];
                const int row = cta_rank * 128 + ep_warp * 32;
                const int col = mainloop_stage * BLOCK_N + n * 8;
                const int addr = taddr + (row << 16) + col;
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                            : "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3]),
                              "=f"(tmp[4]), "=f"(tmp[5]), "=f"(tmp[6]), "=f"(tmp[7])
                            : "r"(addr));
                asm volatile("tcgen05.wait::ld.sync.aligned;");

                __nv_bfloat162 out[4];
                for (int i = 0; i < 4; i++)
                    out[i] = __floats2bfloat162_rn(tmp[i * 2], tmp[i * 2 + 1]);

                __nv_bfloat16* out_ptr = C_ptr + (bid_m * BLOCK_M + ep_tid) * N + (bid_n * BLOCK_N + n * 8);
                *reinterpret_cast<int4*>(out_ptr) = *reinterpret_cast<int4*>(out);
            }

            if (elect_sync()) {
                const int mbar_addr = (epilogue_mbar_addr + mainloop_stage * 8) & 0xFEFFFFFF;
                mbarrier_arrive(mbar_addr);
            }
            mainloop_stage = (mainloop_stage + 1) % 2;
            if (mainloop_stage == 0) mainloop_phase ^= 1;
        }
    }

    if constexpr (CTA_GROUP > 1) {
        asm volatile("barrier.cluster.arrive.release.aligned;");
        asm volatile("barrier.cluster.wait.acquire.aligned;");
    } else {
        __syncthreads();
    }
    if (warp_id == 0) tcgen05_dealloc<CTA_GROUP>(taddr, BLOCK_N * 2);
}


#define MAKE_LAUNCHER(BN_, BK_, CG_, NS_)                                       \
extern "C" __global__ __cluster_dims__(CG_, 1, 1) __launch_bounds__(TB_SIZE)    \
void matmul_b31_v6_bn##BN_##_bk##BK_##_cg##CG_##_ns##NS_(                       \
    const __grid_constant__ CUtensorMap A_tmap,                                 \
    const __grid_constant__ CUtensorMap B_tmap,                                 \
    __nv_bfloat16* C_ptr, int M, int N, int K)                                  \
{                                                                                \
    b31_v6_impl<BN_, BK_, CG_, NS_>(&A_tmap, &B_tmap, C_ptr, M, N, K);           \
}

MAKE_LAUNCHER(256, 64, 2, 7)
MAKE_LAUNCHER(256, 64, 2, 6)
MAKE_LAUNCHER(256, 64, 2, 5)
MAKE_LAUNCHER(256, 64, 2, 4)
MAKE_LAUNCHER(256, 128, 2, 3)

#undef MAKE_LAUNCHER
