// b32_v7: port of gau-nernst's matmul_v7 (a/b/c variants).
//
// v7 = v6 + cleaner descriptor encoding (AB_desc precomputed, MMA loop
// only adds the +32-byte K-step), MMA warp allocates TMEM (overlaps with
// TMA), and a fused TMEM→GMEM epilogue (no SMEM staging).
//
// Variants:
//   v7a  — GRID = 148 (NUM_BLOCKS = SM count)
//   v7b  — GRID = 128
//   v7c  — GRID = 128 + EPILOGUE_CACHE_MOD=true (st.global.L1::no_allocate)
//
// API: A (M, K) and B (N, K) row-major.  Python wrapper handles transpose
// caching.

#include "_gn_common.cuh"

using namespace gn;

#ifndef LB_MIN_BLOCKS
#define LB_MIN_BLOCKS 1
#endif

constexpr int NUM_WARPS = 6;
constexpr int TB_SIZE   = NUM_WARPS * GN_WARP_SIZE;
constexpr int BLOCK_M   = 128;
constexpr int BLOCK_K   = 64;
constexpr int MMA_K     = 16;


template <int BLOCK_N, int CTA_GROUP, int NUM_STAGES, bool EPILOGUE_CACHE_MOD>
__device__ __forceinline__ void b32_v7_impl(
    const CUtensorMap* A_tmap_p,
    const CUtensorMap* B_tmap_p,
    __nv_bfloat16* C_ptr,
    int M, int N, int K
) {
    const CUtensorMap& A_tmap = *A_tmap_p;
    const CUtensorMap& B_tmap = *B_tmap_p;

    const int tid      = threadIdx.x;
    const int bid      = warp_uniform(blockIdx.x);
    const int num_bids = warp_uniform(gridDim.x);
    const int warp_id  = warp_uniform(tid / GN_WARP_SIZE);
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

    // mbarriers are placed at the END of the SMEM region (upstream layout).
    const int tma_mbar_addr      = smem + (A_size + B_size) * NUM_STAGES;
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
            mbarrier_init(epilogue_mbar_addr + i * 8, 4 * CTA_GROUP * GN_WARP_SIZE);
        }
        asm volatile("fence.mbarrier_init.release.cluster;");
    }

    if constexpr (CTA_GROUP > 1) {
        asm volatile("barrier.cluster.arrive.relaxed.aligned;");
        asm volatile("barrier.cluster.wait.acquire.aligned;");
    } else {
        __syncthreads();
    }

    auto compute_bid_m = [&](int b) {
        constexpr int GROUP_M = 2;
        return b / (grid_n * GROUP_M) * GROUP_M + (b % GROUP_M);
    };
    auto compute_bid_n = [&](int b) {
        constexpr int GROUP_M = 2;
        return (b / GROUP_M) % grid_n;
    };

    if (warp_id == NUM_WARPS - 2) {
        // TMA warp (warp 4)
        if (elect_sync()) {
            int tma_stage = 0;
            int mma_phase = 1;
            const int tma_mbar_addr_ = tma_mbar_addr & 0xFEFFFFFF;

            for (int this_bid = bid; this_bid < num_tiles; this_bid += num_bids) {
                const int bid_m = compute_bid_m(this_bid);
                const int bid_n = compute_bid_n(this_bid);
                const int off_m = bid_m * BLOCK_M;
                const int off_n = bid_n * BLOCK_N + cta_rank * (BLOCK_N / CTA_GROUP);

                for (int iter_k = 0; iter_k < num_iters; iter_k++) {
                    const int mbar_addr = tma_mbar_addr_ + tma_stage * 8;
                    const int A_smem = smem + tma_stage * (A_size + B_size);
                    const int B_smem = A_smem + A_size;

                    mbarrier_wait(mma_mbar_addr + tma_stage * 8, mma_phase);

                    tma_3d_g2s<CTA_GROUP>(A_smem, &A_tmap, 0, off_m, iter_k, mbar_addr);
                    tma_3d_g2s<CTA_GROUP>(B_smem, &B_tmap, 0, off_n, iter_k, mbar_addr);
                    mbarrier_arrive_expect_tx(mbar_addr, A_size + B_size);

                    tma_stage = (tma_stage + 1) % NUM_STAGES;
                    if (tma_stage == 0) mma_phase ^= 1;
                }
            }
        }
    } else if (warp_id == NUM_WARPS - 1) {
        // MMA warp (warp 5).  Allocates TMEM in-line — overlaps with TMA
        // prologue rather than blocking it as in v6.
        tcgen05_alloc<CTA_GROUP>(epilogue_mbar_addr + 8 * 2, BLOCK_N * 2);

        constexpr uint32_t MMA_M = BLOCK_M * CTA_GROUP;
        constexpr uint32_t MMA_N = BLOCK_N;
        constexpr uint32_t i_desc =
            (1U << 4U) | (1U << 7U) | (1U << 10U) |
            (MMA_N >> 3U << 17U) | (MMA_M >> 4U << 24U);

        // SMEM descriptor template: SBO=8*128, swizzle=128B, bit 46.  The
        // smem-address field is OR'd in per call.
        constexpr uint64_t AB_desc =
            (desc_encode(8 * 128) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);

        if (cta_rank == 0 && elect_sync()) {
            int tma_stage = 0;
            int tma_phase = 0;
            int mainloop_stage = 0;
            int epilogue_phase = 1;
            constexpr int16_t cta_mask = (1 << CTA_GROUP) - 1;

            for (int this_bid = bid; this_bid < num_tiles; this_bid += num_bids) {
                mbarrier_wait(epilogue_mbar_addr + mainloop_stage * 8, epilogue_phase);

                for (int iter_k = 0; iter_k < num_iters; iter_k++) {
                    const int A_smem = smem + tma_stage * (A_size + B_size);
                    const int B_smem = A_smem + A_size;
                    const int tmem   = mainloop_stage * BLOCK_N;

                    uint64_t a_desc = AB_desc | (A_smem >> 4);
                    uint64_t b_desc = AB_desc | (B_smem >> 4);

                    mbarrier_wait(tma_mbar_addr + tma_stage * 8, tma_phase);
                    asm volatile("tcgen05.fence::after_thread_sync;");

                    tcgen05_mma_f16<CTA_GROUP>(tmem, a_desc, b_desc, i_desc, iter_k);
                    for (int k = 1; k < BLOCK_K / MMA_K; k++) {
                        a_desc += (32 >> 4);
                        b_desc += (32 >> 4);
                        tcgen05_mma_f16<CTA_GROUP>(tmem, a_desc, b_desc, i_desc, 1);
                    }
                    tcgen05_commit_mcast<CTA_GROUP>(mma_mbar_addr + tma_stage * 8, cta_mask);

                    tma_stage = (tma_stage + 1) % NUM_STAGES;
                    if (tma_stage == 0) tma_phase ^= 1;
                }

                tcgen05_commit_mcast<CTA_GROUP>(mainloop_mbar_addr + mainloop_stage * 8, cta_mask);
                mainloop_stage = (mainloop_stage + 1) % 2;
                if (mainloop_stage == 0) epilogue_phase ^= 1;
            }
        }
    } else {
        // Epilogue warps (warp 0..3)
        int mainloop_stage = 0;
        int mainloop_phase = 0;
        auto epilogue_sync = []() {
            asm volatile("bar.sync %0, %1;" :: "r"(1), "r"(4 * GN_WARP_SIZE) : "memory");
        };

        for (int this_bid = bid; this_bid < num_tiles; this_bid += num_bids) {
            const int bid_m = compute_bid_m(this_bid);
            const int bid_n = compute_bid_n(this_bid);

            if (warp_id == 0)
                mbarrier_wait(mainloop_mbar_addr + mainloop_stage * 8, mainloop_phase);
            epilogue_sync();
            asm volatile("tcgen05.fence::after_thread_sync;");

            constexpr int WIDTH = 16;
            for (int n = 0; n < BLOCK_N / WIDTH; n++) {
                const int t_row = cta_rank * 128 + warp_id * 32;
                const int t_col = mainloop_stage * BLOCK_N + n * WIDTH;
                const int t_addr = (t_row << 16) + t_col;

                const int g_row = bid_m * BLOCK_M + tid;
                const int g_col = bid_n * BLOCK_N + n * WIDTH;

                if constexpr (EPILOGUE_CACHE_MOD)
                    asm volatile(
                        "{\n"
                        ".reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15;\n"
                        ".reg .b32 b0, b1, b2, b3, b4, b5, b6, b7;\n"
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32\n"
                        "  {f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15}, [%1];\n"
                        "tcgen05.wait::ld.sync.aligned;\n"
                        "cvt.rn.bf16x2.f32 b0, f1, f0;\n"
                        "cvt.rn.bf16x2.f32 b1, f3, f2;\n"
                        "cvt.rn.bf16x2.f32 b2, f5, f4;\n"
                        "cvt.rn.bf16x2.f32 b3, f7, f6;\n"
                        "cvt.rn.bf16x2.f32 b4, f9, f8;\n"
                        "cvt.rn.bf16x2.f32 b5, f11, f10;\n"
                        "cvt.rn.bf16x2.f32 b6, f13, f12;\n"
                        "cvt.rn.bf16x2.f32 b7, f15, f14;\n"
                        "st.relaxed.cta.global.L1::no_allocate.v8.b32 [%0], {b0, b1, b2, b3, b4, b5, b6, b7};\n"
                        "}"
                        :: "l"(C_ptr + g_row * N + g_col), "r"(t_addr));
                else
                    asm volatile(
                        "{\n"
                        ".reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15;\n"
                        ".reg .b32 b0, b1, b2, b3, b4, b5, b6, b7;\n"
                        "tcgen05.ld.sync.aligned.32x32b.x16.b32\n"
                        "  {f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15}, [%1];\n"
                        "tcgen05.wait::ld.sync.aligned;\n"
                        "cvt.rn.bf16x2.f32 b0, f1, f0;\n"
                        "cvt.rn.bf16x2.f32 b1, f3, f2;\n"
                        "cvt.rn.bf16x2.f32 b2, f5, f4;\n"
                        "cvt.rn.bf16x2.f32 b3, f7, f6;\n"
                        "cvt.rn.bf16x2.f32 b4, f9, f8;\n"
                        "cvt.rn.bf16x2.f32 b5, f11, f10;\n"
                        "cvt.rn.bf16x2.f32 b6, f13, f12;\n"
                        "cvt.rn.bf16x2.f32 b7, f15, f14;\n"
                        "st.global.v8.b32 [%0], {b0, b1, b2, b3, b4, b5, b6, b7};\n"
                        "}"
                        :: "l"(C_ptr + g_row * N + g_col), "r"(t_addr));
            }

            const int mbar_addr = (epilogue_mbar_addr + mainloop_stage * 8) & 0xFEFFFFFF;
            mbarrier_arrive(mbar_addr);

            mainloop_stage = (mainloop_stage + 1) % 2;
            if (mainloop_stage == 0) mainloop_phase ^= 1;
        }

        if constexpr (CTA_GROUP > 1) {
            asm volatile("barrier.cluster.arrive.relaxed.aligned;");
            asm volatile("barrier.cluster.wait.acquire.aligned;");
        } else {
            epilogue_sync();
        }
        if (warp_id == 0) tcgen05_dealloc<CTA_GROUP>(0, BLOCK_N * 2);
    }
}


#define MAKE_LAUNCHER(NAME_, BN_, CG_, NS_, MOD_)                               \
extern "C" __global__ __cluster_dims__(CG_, 1, 1) __launch_bounds__(TB_SIZE)    \
void matmul_b32_##NAME_##_bn##BN_##_cg##CG_##_ns##NS_(                          \
    const __grid_constant__ CUtensorMap A_tmap,                                 \
    const __grid_constant__ CUtensorMap B_tmap,                                 \
    __nv_bfloat16* C_ptr, int M, int N, int K)                                  \
{                                                                                \
    b32_v7_impl<BN_, CG_, NS_, MOD_>(&A_tmap, &B_tmap, C_ptr, M, N, K);          \
}

// NS fixed at 7 (max that fits B200's 232-KiB opt-in SMEM with room for
// mbarriers): per_stage = (128 + 128)*64*2 = 32 KiB → 7 * 32 KiB = 224 KiB.
MAKE_LAUNCHER(v7,  256, 2, 7, false)
MAKE_LAUNCHER(v7c, 256, 2, 7, true)

#undef MAKE_LAUNCHER
