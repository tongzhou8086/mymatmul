// b25_ep: b20_bkn + software-pipelined TMEM drain.
//
// b20's epilogue stalls on every tcgen05_wait_ld inside the drain loop:
//
//   for (n = 0; n < BLOCK_N; n += 8) {
//       tcgen05_ld_32x32b_x8(addr, tmp);  // issue a load
//       tcgen05_wait_ld();                 // STALL until this load done
//       pack + store;
//   }
//
// tcgen05.wait::ld waits for ALL pending tcgen05.ld to complete, so we
// can issue MULTIPLE loads back-to-back and wait once.  This lets the
// TMEM port have multiple loads in flight, hiding their latency.
//
// b25_ep batches the loads:
//
//   for (batch in 0..N_BATCHES) {
//       for (i in 0..LD_BATCH) tcgen05_ld_32x32b_x8(addr + i*8, tmp[i]);
//       tcgen05_wait_ld();           // wait for ALL LD_BATCH loads
//       for (i in 0..LD_BATCH) pack + store tmp[i];
//   }
//
// LD_BATCH=1 is identical to b20_bkn.  Larger LD_BATCH costs registers
// (LD_BATCH * 8 floats per lane live simultaneously) but lets more loads
// overlap.  Autotuned over {1, 2, 4, 8, 16, 32} (filtered to legal
// values where LD_BATCH divides BLOCK_N/8).
//
// ─────────────────────────────────────────────────────────────────────
// original b20_bkn header below:
// b20_bkn: b17_hoist + K-major B (no transpose required).
//
// API change: takes B as (K, N) row-major directly — no `B.t().contiguous()`
// in the launcher.  This matches PyTorch's standard `A @ B` convention and
// cuBLAS' default flag combination.
//
// Kernel changes:
//   - SMEM B layout: [NS][BN/64][BK][64] instead of [NS][BK/64][BN][64].
//     Same byte allocation, different indexing.
//   - TMA descriptor for B: built over (K, N) with box (BK, 64).  Each
//     LOAD_TILE issues BN/64 TMA bulks (vs BK/64 in b17), each loading
//     a (BK, 64) sub-tile.
//   - MMA B descriptor uses make_desc_K_major: LBO = BK*128 (stride
//     between N-sub-tiles in SMEM), SBO = 1024 (same 8-row swizzle
//     period), bit 46 KEPT = 1, swizzle = 128B.  The "K-major-ness" of B
//     is encoded ENTIRELY in the LBO field — not bit 46 as we initially
//     assumed in the failed b16_bkn attempt.  Discovered by inspecting
//     Triton's compiled PTX for triton_blackwell_kn.
//
// (Previous header retained below.)
//
// b17_hoist: b12_ws + MMA descriptors hoisted above WAIT.
//
// b12_ws: b8_wb + warp specialization (gau-nernst v4 style).
// In b8, a single thread (warp 0's elected lane) issued BOTH TMA loads and
// MMAs sequentially, alternating roles each K-iter.  Even though both
// operations are async, the issuer-thread itself spent cycles flipping
// between roles.  b12 splits the work across two dedicated warps:
//
//   Warp 0 (TMA warp): owns LOAD_TILE.  Waits on mma_done[slot] (slot free),
//                       issues async TMA, fires mbarrier_arrive_expect_tx.
//
//   Warp 1 (MMA warp): owns MMA_ASYNC.  Waits on tile_ready[slot] (data
//                       arrived), issues tcgen05.mma + commit.
//
//   Warps 2,3:          idle during main loop, active in epilogue.
//
// Each warp runs its own steady-state loop, decoupled via the same mbarrier
// pair as before (tile_ready[NS], mma_done[NS]).  The two warps' loops can
// progress concurrently on the same SM — warp 0 issuing the next TMA while
// warp 1 issues the current MMA.
//
// The producer-consumer pattern:
//
//   ┌─ Warp 0 (TMA) ──────────┐         ┌─ Warp 1 (MMA) ──────────┐
//   │ prologue: NS-1 LOADs    │         │                         │
//   │                         │         │                         │
//   │ loop:                   │         │ loop:                   │
//   │   wait mma_done[slot]   │ ←──┐    │   wait tile_ready[slot] │ ←──┐
//   │   LOAD_TILE(slot)       │ ───┼──→ │   MMA_ASYNC(slot)       │    │
//   │   (fires tile_ready)    │    │    │   (fires mma_done)      │ ───┘
//   │                         │    └────┴─────────────────────────┘
//   └─────────────────────────┘
//
// Final sync: MMA warp does one extra `tcgen05.commit(&all_mmas_done)` after
// its loop; this is a deferred arrival that fires when ALL preceding MMAs
// from this thread have retired.  All warps wait on `all_mmas_done` before
// running the epilogue.
//
// SMEM-staging layout: C_sh[BM][BN + 8] in BF16, with +8 BF16 row padding to
// break the 128-B power-of-2 row stride that would otherwise cause 32-way
// bank conflicts on the per-lane writes.
//
// SMEM layout (per stage, 128B-swizzled — same as b5):
//   A[NS][BLOCK_K / 64][BLOCK_M][64]
//   B[NS][BLOCK_K / 64][BLOCK_N][64]
//
// Total SMEM = NS × (BLOCK_M + BLOCK_N) × BLOCK_K × 2 bytes.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda.h>

#ifndef LB_MIN_BLOCKS
#define LB_MIN_BLOCKS 1
#endif

constexpr int WARP_SIZE = 32;

// ── mbarrier helpers ────────────────────────────────────────────────────────

__device__ __forceinline__ void mbarrier_init(uint32_t mb, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mb), "r"(count));
}

__device__ __forceinline__ void mbarrier_wait(uint32_t mb, uint32_t phase) {
    asm volatile(
        "{\n\t .reg .pred P;\n\t"
        "WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
        "@P bra DONE_%=;\n\t"
        "bra WAIT_%=;\n\t"
        "DONE_%=:\n\t"
        "}"
        :: "r"(mb), "r"(phase) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t mb, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(mb), "r"(bytes) : "memory");
}

// `elect.sync` — one lane in the warp returns true, others false.
__device__ __forceinline__ bool elect_sync() {
    uint32_t pred = 0;
    asm volatile(
        "{\n\t .reg .pred px;\n\t"
        "elect.sync _|px, %1;\n\t"
        "@px mov.s32 %0, 1;\n\t"
        "}"
        : "+r"(pred) : "r"(0xFFFFFFFF));
    return pred;
}

// ── TMA load (2D) ───────────────────────────────────────────────────────────

__device__ __forceinline__ void tma_2d_load(
    uint32_t smem_dst, const void* tmap, int x, int y, uint32_t mbar
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_dst), "l"(tmap), "r"(x), "r"(y), "r"(mbar) : "memory");
}

// ── tcgen05 PTX wrappers ────────────────────────────────────────────────────

__device__ __forceinline__ void tcgen05_alloc(uint32_t smem_dst, uint32_t n_cols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_dst), "r"(n_cols) : "memory");
}
__device__ __forceinline__ void tcgen05_relinquish() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tcgen05_dealloc(uint32_t taddr, uint32_t n_cols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(taddr), "r"(n_cols) : "memory");
}
__device__ __forceinline__ void tcgen05_mma(
    uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, bool enable_d
) {
    asm volatile(
        "{\n\t .reg .pred P;\n\t"
        "setp.ne.b32 P, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, P;\n\t"
        "}"
        :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc),
           "r"((uint32_t)enable_d) : "memory");
}
__device__ __forceinline__ void tcgen05_commit(uint32_t smem_bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(smem_bar) : "memory");
}
__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;");
}
__device__ __forceinline__ void tcgen05_wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tcgen05_ld_32x32b_x8(uint32_t taddr, float* out) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=f"(out[0]), "=f"(out[1]), "=f"(out[2]), "=f"(out[3]),
          "=f"(out[4]), "=f"(out[5]), "=f"(out[6]), "=f"(out[7])
        : "r"(taddr));
}

// ── Matrix descriptor ────────────────────────────────────────────────────────
//
// MN-major form (used for A always; used for B in b12_ws/b17_hoist where B is
// laid out as (N, K) in SMEM):
//   start | (SBO=1024 encoded as 64) << 32 | bit 46 | bit 62
//
// K-major form (used for B in b20 where B is (K, N) row-major and SMEM stores
// it as [BN/64][BK][64] sub-tiles):
//   start | LBO = BK*128 (encoded as BK*8) << 16 | SBO = 1024 << 32 | bit 46
//   | bit 62
//
// Discovered from Triton-generated PTX (see notes-blackwell/matmul_journey.md):
// the layout difference between MN-major B and K-major B is encoded entirely
// in the LBO field — bit 46 stays set in both.
__device__ __forceinline__ uint64_t make_desc(uint32_t smem_addr) {
    auto enc = [](uint64_t v) { return (v >> 4) & 0x3FFFULL; };
    constexpr uint64_t SBO = 8 * 128;
    return enc((uint64_t)smem_addr)
         | (enc(SBO) << 32)
         | (1ULL << 46)
         | (2ULL << 61);
}

__device__ __forceinline__ uint64_t make_desc_K_major(uint32_t smem_addr,
                                                      int block_k_bytes) {
    auto enc = [](uint64_t v) { return (v >> 4) & 0x3FFFULL; };
    const uint64_t LBO = (uint64_t)block_k_bytes;   // BK * 128
    constexpr uint64_t SBO = 8 * 128;                // 1024
    return enc((uint64_t)smem_addr)
         | (enc(LBO) << 16)
         | (enc(SBO) << 32)
         | (1ULL << 46)
         | (2ULL << 61);
}

__device__ __forceinline__ uint32_t make_idesc_bf16(int M, int N) {
    uint32_t d = 0;
    d |= (1u << 4);                                    // c_format = F32
    d |= (1u << 7);                                    // a_format = BF16
    d |= (1u << 10);                                   // b_format = BF16
    d |= (1u << 16);                                   // B is K-major (discovered from Triton PTX)
    d |= (((uint32_t)(N >> 3) & 0x3F) << 17);          // n_dim
    d |= (((uint32_t)(M >> 4) & 0x1F) << 24);          // m_dim
    return d;
}

// ── Kernel ──────────────────────────────────────────────────────────────────

template <int BLOCK_N, int BLOCK_K, int NUM_STAGES, int LD_BATCH>
__device__ __forceinline__ void b25_ep_impl(
    const CUtensorMap* A_tmap,
    const CUtensorMap* B_tmap,
    __nv_bfloat16* C_ptr,
    int M, int N, int K
) {
    constexpr int BLOCK_M = 128;
    constexpr int MMA_K   = 16;
    constexpr int NUM_WARPS = 4;
    constexpr int TB_SIZE = NUM_WARPS * WARP_SIZE;
    static_assert(BLOCK_K % 64 == 0, "BLOCK_K must be a multiple of 64 for 64-wide K-tiles");
    static_assert(NUM_STAGES >= 2, "NUM_STAGES must be ≥ 2 (NS=1 == b5_tma, no prefetch)");

    const int tid     = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int bid     = blockIdx.x;

    const int grid_m = M / BLOCK_M;
    const int grid_n = N / BLOCK_N;
    const int bid_m  = bid / grid_n;
    const int bid_n  = bid % grid_n;
    const int off_m  = bid_m * BLOCK_M;
    const int off_n  = bid_n * BLOCK_N;

    // ── Pipeline state ──────────────────────────────────────────────────────
    //
    //   NUM_STAGES SMEM ring-buffer slots, each with its own pair of mbarriers:
    //     tile_ready_mbar[s] — fires when TMA finishes loading slot s
    //     mma_done_mbar[s]   — fires when all MMAs consuming slot s have completed
    //
    //   Main-loop pipelining: at any moment up to NS-1 TMA loads + 1 MMA may
    //   be in flight.  Each slot is "owned" by one of {load, compute, free}
    //   in round-robin fashion.
    //
    constexpr int A_SLOT_BYTES = BLOCK_M * BLOCK_K * sizeof(__nv_bfloat16);
    constexpr int B_SLOT_BYTES = BLOCK_N * BLOCK_K * sizeof(__nv_bfloat16);
    constexpr int CP_BYTES_PER_TILE = A_SLOT_BYTES + B_SLOT_BYTES;

    extern __shared__ __align__(1024) char smem[];
    const uint32_t SMEM_BASE = (uint32_t)__cvta_generic_to_shared(smem);
    #define A_SMEM_SLOT(s_) (SMEM_BASE + (s_) * A_SLOT_BYTES)
    #define B_SMEM_SLOT(s_) (SMEM_BASE + NUM_STAGES * A_SLOT_BYTES + (s_) * B_SLOT_BYTES)

    __shared__ uint64_t tile_ready_mbar[NUM_STAGES];
    __shared__ uint64_t mma_done_mbar[NUM_STAGES];
    // Extra mbarrier the MMA warp arms via one final tcgen05.commit; fires
    // when ALL preceding MMAs from the MMA warp have retired.  All warps
    // wait on it before running the epilogue.
    __shared__ uint64_t all_mmas_done;
    __shared__ uint32_t tmem_addr_holder[1];

    // ── One-time setup ──────────────────────────────────────────────────────
    //
    // mbarrier_init sets each barrier to {arrival_count=1, tx_count=0, parity=0}.
    // When BOTH counters reach 0, the hardware atomically flips parity AND
    // resets the counters back to {1, 0, !parity} — that's the auto-reset
    // that lets us reuse the same mbarrier across NS K-iters per slot.
    //
    // Pre-arrive trick for mma_done_mbar[NS-1]:
    //   iter 0's WAIT_ON_MMA(prev=NS-1) runs before any real MMA has been
    //   issued on that slot.  We pre-fire ONE mbarrier.arrive immediately
    //   after init, which decrements arrival 1→0; both counters now 0, so
    //   parity flips to 1 and the mbarrier auto-resets.  The slot now sits
    //   in the "phase 0 has completed" state, so the first WAIT(phase=0)
    //   returns immediately — no branch needed for the iter-0 boundary.
    //   (Pre-arriving the other slots would put them out of phase with our
    //   software mirror, so we don't.)
    if (warp_id == 0 && elect_sync()) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; s++) {
            mbarrier_init((uint32_t)__cvta_generic_to_shared(&tile_ready_mbar[s]), 1);
            mbarrier_init((uint32_t)__cvta_generic_to_shared(&mma_done_mbar[s]),   1);
        }
        mbarrier_init((uint32_t)__cvta_generic_to_shared(&all_mmas_done), 1);
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&mma_done_mbar[NUM_STAGES - 1]))
                     : "memory");
        // Publish init+arrive to other threads before they reach __syncthreads.
        asm volatile("fence.mbarrier_init.release.cluster;");
    } else if (warp_id == 1) {
        tcgen05_alloc((uint32_t)__cvta_generic_to_shared(tmem_addr_holder), BLOCK_N);
    }
    __syncthreads();
    const uint32_t taddr = tmem_addr_holder[0];

    // Software mirrors of each mbarrier's internal parity bit.  Each warp
    // tracks only the mbarriers IT waits on:
    //   TMA warp waits on mma_done   → needs mma_done_phase[NS]
    //   MMA warp waits on tile_ready → needs tile_ready_phase[NS]
    // Other warps don't wait on either of these (they only wait on
    // all_mmas_done at the end).
    const uint32_t idesc = make_idesc_bf16(BLOCK_M, BLOCK_N);

    // ── Pipeline event macros ───────────────────────────────────────────────
    // Each macro is one event; the K-loop below reads as the dependency graph.
    //
    //   LOAD_TILE(slot, k0)
    //       Issue async TMA load of K-tile k0 into SMEM slot `slot`.
    //       Signals tile_ready_mbar[slot] when bytes have landed in SMEM.
    //
    //   WAIT_ON_TILE(slot)
    //       Block all threads until LOAD_TILE(slot, _) has completed.
    //       Ensures SMEM data is visible to tcgen05.mma (issues the required
    //       async-proxy fence).
    //
    //   MMA_ASYNC(slot, first_iter)
    //       Issue all K_MMAS tcgen05.mma's consuming SMEM slot `slot`,
    //       accumulating into D (TMEM).  On the very first MMA of the kernel
    //       (first_iter && first_mma), overwrite D instead of accumulating.
    //       Signals mma_done_mbar[slot] when all MMAs have completed.
    //
    //   WAIT_ON_MMA(slot)
    //       Block all threads until MMA_ASYNC(slot, _) has completed.
    //       After this, the SMEM slot is free to be re-loaded.

// Note: in warp-spec, this macro is called ONLY from inside the TMA warp's
// `if (warp_id == 0 && elect_sync())` block, so no internal warp gating
// (would always be false otherwise).
// LOAD_TILE in b20:
//   A: same as b17 — BK/64 sub-tiles of shape (BM, 64).
//   B: NEW — BN/64 sub-tiles of shape (BK, 64).  Global B is (K, N) row-major;
//      TMA coords for B are (x=N-offset, y=K-offset).
#define LOAD_TILE(slot_, k0_)                                                          \
    do {                                                                                \
        const int _slot = (slot_);                                                      \
        const uint32_t _mb = (uint32_t)__cvta_generic_to_shared(&tile_ready_mbar[_slot]); \
        /* A: (BM, BK) tile loaded as BK/64 sub-tiles of (BM, 64). */                    \
        _Pragma("unroll")                                                               \
        for (int _k = 0; _k < BLOCK_K / 64; _k++) {                                     \
            const int _off_k = (k0_) + _k * 64;                                         \
            tma_2d_load(A_SMEM_SLOT(_slot) + _k * BLOCK_M * 128,                        \
                        A_tmap, _off_k, off_m, _mb);                                    \
        }                                                                               \
        /* B: (BK, BN) tile loaded as BN/64 sub-tiles of (BK, 64). */                    \
        _Pragma("unroll")                                                               \
        for (int _n = 0; _n < BLOCK_N / 64; _n++) {                                     \
            tma_2d_load(B_SMEM_SLOT(_slot) + _n * BLOCK_K * 128,                        \
                        B_tmap, off_n + _n * 64, (k0_), _mb);                           \
        }                                                                               \
        mbarrier_arrive_expect_tx(_mb, CP_BYTES_PER_TILE);                              \
    } while (0)

#define WAIT_ON_TILE(slot_)                                                       \
    do {                                                                                \
        const int _slot = (slot_);                                                      \
        const uint32_t _mb = (uint32_t)__cvta_generic_to_shared(&tile_ready_mbar[_slot]); \
        mbarrier_wait(_mb, tile_ready_phase[_slot]);                                    \
        tile_ready_phase[_slot] ^= 1;                                                   \
        /* async-proxy → tcgen05 visibility: required between TMA and MMA */            \
        asm volatile("tcgen05.fence::after_thread_sync;");                              \
    } while (0)

// Note: in warp-spec, this macro is called ONLY from inside the MMA warp's
// `if (warp_id == 1 && elect_sync())` block, so no internal warp gating
// here (would always be false otherwise).
#define MMA_ASYNC(slot_, first_iter_)                                                   \
    do {                                                                                \
        const int _slot = (slot_);                                                      \
        _Pragma("unroll")                                                               \
        for (int _k1 = 0; _k1 < BLOCK_K / 64; _k1++) {                                  \
            _Pragma("unroll")                                                           \
            for (int _k2 = 0; _k2 < 64 / MMA_K; _k2++) {                                \
                const uint64_t _a = make_desc(                                          \
                    A_SMEM_SLOT(_slot) + _k1 * BLOCK_M * 128 + _k2 * 32);               \
                const uint64_t _b = make_desc(                                          \
                    B_SMEM_SLOT(_slot) + _k1 * BLOCK_N * 128 + _k2 * 32);               \
                const bool _accumulate = !(first_iter_) || _k1 > 0 || _k2 > 0;          \
                tcgen05_mma(taddr, _a, _b, idesc, _accumulate);                         \
            }                                                                           \
        }                                                                               \
        tcgen05_commit(                                                                 \
            (uint32_t)__cvta_generic_to_shared(&mma_done_mbar[_slot]));                 \
    } while (0)

#define WAIT_ON_MMA(slot_)                                                              \
    do {                                                                                \
        const int _slot = (slot_);                                                      \
        const uint32_t _mb = (uint32_t)__cvta_generic_to_shared(&mma_done_mbar[_slot]); \
        mbarrier_wait(_mb, mma_done_phase[_slot]);                                      \
        mma_done_phase[_slot] ^= 1;                                                     \
    } while (0)

    // ── Warp-specialized main loop ──────────────────────────────────────────
    //
    //   Warp 0 (TMA warp):
    //     prologue: NS-1 loads
    //     loop:     wait mma_done[slot]  →  LOAD_TILE(slot)
    //
    //   Warp 1 (MMA warp):
    //     loop:     wait tile_ready[slot]  →  MMA_ASYNC(slot)
    //     final:    tcgen05.commit(all_mmas_done)
    //
    //   Warps 2,3: skip straight to the final all_mmas_done wait.
    //
    //   First-iter caveat (same as b8): TMA warp's first wait at k=0 targets
    //   slot NS-1's mma_done — but no MMA has run on it yet.  The setup-time
    //   pre-arrive on mma_done_mbar[NS-1] makes that first WAIT(phase=0)
    //   succeed immediately.

    const int num_tiles = K / BLOCK_K;

    if (warp_id == 0 && elect_sync()) {
        // ── TMA warp ────────────────────────────────────────────────────────
        uint32_t mma_done_phase[NUM_STAGES] = {};

        // Prologue: NS-1 TMA loads with no waits (slots 0..NS-2 start empty).
        #pragma unroll
        for (int s = 0; s < NUM_STAGES - 1; s++) {
            LOAD_TILE(s, s * BLOCK_K);
        }

        // Main loop: each iter reloads ONE slot once its MMA has retired.
        for (int k = 0; k < num_tiles - (NUM_STAGES - 1); k++) {
            const int slot = (k + NUM_STAGES - 1) % NUM_STAGES;
            const uint32_t mb =
                (uint32_t)__cvta_generic_to_shared(&mma_done_mbar[slot]);
            mbarrier_wait(mb, mma_done_phase[slot]);
            mma_done_phase[slot] ^= 1;
            LOAD_TILE(slot, (k + NUM_STAGES - 1) * BLOCK_K);
        }
    }
    else if (warp_id == 1 && elect_sync()) {
        // ── MMA warp (descriptor-hoisted) ───────────────────────────────────
        // Hoist descriptor encoding ABOVE the WAIT so the post-WAIT critical
        // path is just {phase-flip, fence, MMA-issue}.  Descriptors only
        // depend on `slot`, not on the tile being loaded, so they can be
        // computed any time before MMA issue.
        uint32_t tile_ready_phase[NUM_STAGES] = {};
        constexpr int K_MMAS = BLOCK_K / MMA_K;   // 4 for BK=64

        for (int k = 0; k < num_tiles; k++) {
            const int slot = k % NUM_STAGES;
            const uint32_t mb =
                (uint32_t)__cvta_generic_to_shared(&tile_ready_mbar[slot]);

            // ── HOIST: precompute all MMA descriptors before WAIT ──────────
            // A: MN-major (unchanged from b17).
            // B: K-major.  Starts at the right K-row offset within
            //    sub-tile 0; the descriptor's LBO field tells the MMA the
            //    stride to the next N-sub-tile.
            constexpr int B_SUB_TILE_BYTES = BLOCK_K * 128;  // BK * 128
            uint64_t a_desc[K_MMAS], b_desc[K_MMAS];
            #pragma unroll
            for (int _kk = 0; _kk < K_MMAS; _kk++) {
                const int _k1 = _kk / 4;
                const int _k2 = _kk % 4;
                a_desc[_kk] = make_desc(
                    A_SMEM_SLOT(slot) + _k1 * BLOCK_M * 128 + _k2 * 32);
                // For B in K-major SMEM [BN/64][BK][64]: 16-K MMA tile
                // starts at K-row (_kk * 16) within sub-tile 0.  The MMA
                // descriptor with LBO = BK*128 will stride to the next
                // N-sub-tile automatically.
                b_desc[_kk] = make_desc_K_major(
                    B_SMEM_SLOT(slot) + (_kk * 16) * 128,
                    B_SUB_TILE_BYTES);
            }

            // ── WAIT critical path: as few inst as possible ────────────────
            mbarrier_wait(mb, tile_ready_phase[slot]);
            tile_ready_phase[slot] ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;");

            // ── Issue MMAs using precomputed descriptors ───────────────────
            #pragma unroll
            for (int _kk = 0; _kk < K_MMAS; _kk++) {
                const bool _accumulate = (k != 0) || (_kk > 0);
                tcgen05_mma(taddr, a_desc[_kk], b_desc[_kk], idesc, _accumulate);
            }
            tcgen05_commit(
                (uint32_t)__cvta_generic_to_shared(&mma_done_mbar[slot]));
        }

        // Final deferred-arrive on all_mmas_done.
        tcgen05_commit((uint32_t)__cvta_generic_to_shared(&all_mmas_done));
    }
    // Warps 2,3 fall through directly to the wait below.

#undef LOAD_TILE
#undef WAIT_ON_TILE
#undef MMA_ASYNC
#undef WAIT_ON_MMA

    // ── Cross-warp converge: every warp waits for the MMA warp's final
    //    deferred arrival.  When this returns, all MMAs have retired and
    //    TMEM holds the final accumulated result.
    mbarrier_wait((uint32_t)__cvta_generic_to_shared(&all_mmas_done), 0);

    // ── Epilogue: TMEM → SMEM → coalesced GMEM ──
    //
    // Reuses the A/B ring-buffer SMEM region as a staging area for the
    // BM × BN C tile (alive only after all MMAs are drained).
    // Layout: C_sh[BM][BN + 8] BF16 — 8-BF16 row pad to break 128 B power-of-2
    // row stride and avoid 32-way bank conflicts on the per-lane writes.
    constexpr int BN_PAD = BLOCK_N + 8;
    auto C_sh = reinterpret_cast<__nv_bfloat16 (*)[BN_PAD]>(smem);

    asm volatile("tcgen05.fence::after_thread_sync;");

    const int lane = tid % WARP_SIZE;
    const int my_row = warp_id * 32 + lane;     // 0..BM-1 — each lane owns one row

    // Phase 1: drain TMEM → SMEM, software-pipelined.
    // Each batch issues LD_BATCH back-to-back tcgen05.ld instructions
    // (each loading 8 cols × 32 rows), then ONE tcgen05.wait::ld to
    // wait for all of them at once.  Multiple loads in flight share the
    // TMEM port's latency-hiding capacity.
    static_assert(BLOCK_N % (8 * LD_BATCH) == 0,
                  "BLOCK_N must be divisible by (8 * LD_BATCH)");
    constexpr int N_BATCHES = BLOCK_N / (8 * LD_BATCH);
    #pragma unroll
    for (int batch = 0; batch < N_BATCHES; batch++) {
        float tmp[LD_BATCH][8];

        // Issue LD_BATCH loads back-to-back.
        #pragma unroll
        for (int b = 0; b < LD_BATCH; b++) {
            const int n = (batch * LD_BATCH + b) * 8;
            uint32_t addr = taddr + ((warp_id * 32) << 16) + n;
            tcgen05_ld_32x32b_x8(addr, tmp[b]);
        }

        // Wait once for the whole batch.
        tcgen05_wait_ld();

        // Pack + store all batched chunks.
        #pragma unroll
        for (int b = 0; b < LD_BATCH; b++) {
            const int n = (batch * LD_BATCH + b) * 8;
            __nv_bfloat162 packed[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                packed[i] = __floats2bfloat162_rn(tmp[b][2*i], tmp[b][2*i+1]);
            }
            *reinterpret_cast<int4*>(&C_sh[my_row][n]) =
                *reinterpret_cast<int4*>(packed);
        }
    }

    // Free TMEM as soon as the drain is committed.
    __syncthreads();
    if (warp_id == 0) {
        tcgen05_dealloc(taddr, BLOCK_N);
    }

    // Phase 2: SMEM → GMEM, coalesced.
    // Flatten the BM × BN tile and distribute 8-BF16 chunks across the 128
    // threads.  32 lanes of one warp end up writing 32 consecutive 16-B chunks
    // of one GMEM row — exactly one cache line per warp.
    constexpr int CHUNK_BF16 = 8;     // 16 bytes per int4 store
    constexpr int N_CHUNKS = BLOCK_N / CHUNK_BF16;
    constexpr int STORES_PER_THREAD = (BLOCK_M * BLOCK_N) / (TB_SIZE * CHUNK_BF16);
    static_assert(STORES_PER_THREAD * TB_SIZE * CHUNK_BF16 == BLOCK_M * BLOCK_N,
                  "BM*BN must be a multiple of TB_SIZE*8");

    #pragma unroll
    for (int s = 0; s < STORES_PER_THREAD; s++) {
        const int flat = tid + s * TB_SIZE;      // chunk index (0..BM*N_CHUNKS-1)
        const int row  = flat / N_CHUNKS;        // SMEM (and GMEM) row
        const int col  = (flat % N_CHUNKS) * CHUNK_BF16;
        const int gr   = off_m + row;
        const int gc   = off_n + col;
        if (gr < M && gc + 7 < N) {
            *reinterpret_cast<int4*>(&C_ptr[gr * N + gc]) =
                *reinterpret_cast<const int4*>(&C_sh[row][col]);
        } else if (gr < M) {
            #pragma unroll
            for (int i = 0; i < 8 && gc + i < N; i++) {
                C_ptr[gr * N + gc + i] = C_sh[row][col + i];
            }
        }
    }
}

// ── Launchers ───────────────────────────────────────────────────────────────

// __grid_constant__ pass-by-value matches what gau-nernst v2 does. pycuda's
// arg-packer copies a 128-byte numpy ndarray into the kernel param area as
// the literal CUtensorMap contents.
#define MAKE_LAUNCHER(BN_, BK_, NS_, LDB_)                                          \
extern "C" __global__ __launch_bounds__(128, LB_MIN_BLOCKS)                         \
void matmul_b25_ep_bm128_bn##BN_##_bk##BK_##_ns##NS_##_ldb##LDB_(                     \
    const __grid_constant__ CUtensorMap A_tmap,                                     \
    const __grid_constant__ CUtensorMap B_tmap,                                     \
    __nv_bfloat16* C_ptr, int M, int N, int K)                                      \
{                                                                                    \
    b25_ep_impl<BN_, BK_, NS_, LDB_>(&A_tmap, &B_tmap, C_ptr, M, N, K);                \
}

// LD_BATCH must divide (BN/8) — the chunk count per warp.
// BN=64  → BN/8=8  → LDB ∈ {1, 2, 4, 8}
// BN=128 → BN/8=16 → LDB ∈ {1, 2, 4, 8, 16}
// BN=256 → BN/8=32 → LDB ∈ {1, 2, 4, 8, 16, 32}
#define LDB_BN64(BN_, BK_, NS_) \
    MAKE_LAUNCHER(BN_, BK_, NS_, 1)  MAKE_LAUNCHER(BN_, BK_, NS_, 2) \
    MAKE_LAUNCHER(BN_, BK_, NS_, 4)  MAKE_LAUNCHER(BN_, BK_, NS_, 8)
#define LDB_BN128(BN_, BK_, NS_) \
    LDB_BN64(BN_, BK_, NS_)  MAKE_LAUNCHER(BN_, BK_, NS_, 16)
#define LDB_BN256(BN_, BK_, NS_) \
    LDB_BN128(BN_, BK_, NS_)  MAKE_LAUNCHER(BN_, BK_, NS_, 32)

#define ROW_BN64(BN_, BK_) \
    LDB_BN64(BN_, BK_, 2) LDB_BN64(BN_, BK_, 3) \
    LDB_BN64(BN_, BK_, 4) LDB_BN64(BN_, BK_, 5)
#define ROW_BN128(BN_, BK_) \
    LDB_BN128(BN_, BK_, 2) LDB_BN128(BN_, BK_, 3) \
    LDB_BN128(BN_, BK_, 4) LDB_BN128(BN_, BK_, 5)
#define ROW_BN256(BN_, BK_) \
    LDB_BN256(BN_, BK_, 2) LDB_BN256(BN_, BK_, 3) \
    LDB_BN256(BN_, BK_, 4) LDB_BN256(BN_, BK_, 5)

ROW_BN64(64, 64)    ROW_BN64(64, 128)    ROW_BN64(64, 256)
ROW_BN128(128, 64)  ROW_BN128(128, 128)  ROW_BN128(128, 256)
ROW_BN256(256, 64)  ROW_BN256(256, 128)  ROW_BN256(256, 256)

#undef ROW_BN64
#undef ROW_BN128
#undef ROW_BN256
#undef LDB_BN64
#undef LDB_BN128
#undef LDB_BN256
#undef MAKE_LAUNCHER
