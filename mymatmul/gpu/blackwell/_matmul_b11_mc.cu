// b11_mc: b10_cl + TMA multicast for B (cta_group::1 MMA still).
//
// Second step toward full cluster cooperation.  Same 2-CTA cluster as b10,
// but now the two CTAs *share* the B tile via TMA multicast.  Each CTA
// still does its own MMA on the full B tile.
//
// Grid change: 2D (grid_m, grid_n) with `__cluster_dims__(2, 1, 1)` along
// x.  Cluster pairs share the same bid_n (N column) — they need the SAME
// B tile, so multicast on B is exactly the right axis to share.
//
// Per LOAD_TILE: CTA 0 in the cluster issues B rows [0, BN/2) along N,
// CTA 1 issues B rows [BN/2, BN); both multicast (mask = 0b11) so each
// CTA's SMEM receives the FULL B tile.  A loads are unchanged (each CTA
// loads its own A).
//
// Sync changes:
//   - mbarrier scope: cta → cluster (needed for cross-CTA arrives)
//   - one cluster.sync() after mbarrier init, so the partner CTA's init
//     is visible before any multicast fires its complete_tx
//   - expect_tx count unchanged (self + partner deposits = full tile)
//
// Bandwidth savings: each CTA reads BN/2·BK from GMEM for B (half) instead
// of BN·BK; total cluster B-traffic = 1 full tile instead of 2.  For our
// best config (BN=256, BK=64): 16 KB instead of 32 KB per CTA per LOAD,
// ~33% fewer total bytes (A unchanged).
//
// Uses a SECOND B TMA descriptor (B_tmap_half) with box_height = BN/2.
//
// Original b8 description below for context:
//
// b7's per-lane GMEM stores are uncoalesced: each lane writes 16 B to its own
// row of GMEM, so 32 lanes of a warp hit 32 separate L2 cache lines.  b8
// stages the C tile into SMEM first (reusing the A/B ring-buffer region —
// dead after the MMA drain), then 128 threads cooperatively stream it to
// GMEM in coalesced 16-B chunks (32 lanes → 1 cache line per warp).
//
// SMEM-staging layout: C_sh[BM][BN + 8] in BF16, with +8 BF16 row padding to
// break the 128-B power-of-2 row stride that would otherwise cause 32-way
// bank conflicts on the per-lane writes.
//
// Same NS-deep TMA prefetch + 2-in-flight MMA main loop as b7.  Main loop body
// (mirrors hopper/_matmul_h2_s8_smem_wb.cu):
//
//     for (k = 0..num_tiles - (NS - 1) - 1) {
//         WAIT_ON_TILE(cur);            // tile cur is ready
//         MMA_ASYNC(cur, k == 0);       // issue MMAs (now 2 in flight: prev + cur)
//         WAIT_ON_MMA(prev);            // drain prev MMA → slot prev free
//         LOAD_TILE(prev, ...);         // reuse the just-freed slot
//     }
//
// The key dependency-chain change vs b6: WAIT_ON_MMA targets the PREVIOUS
// iteration's MMA instead of the current one.  At steady state there are
// always exactly two MMAs in flight, which hides MMA dispatch + warmup latency.
//
// SMEM-slot reuse note: in this pattern, the LOAD destination slot is the
// SAME slot the previous MMA just finished reading (prev = (k-1+NS)%NS =
// (k+NS-1)%NS = nxt's slot).  WAIT_ON_MMA(prev) before LOAD_TILE(prev) is
// what makes the reuse safe.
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

// `mbarrier.init.shared::cta` is correct even for the multicast case — the
// mbarrier lives in THIS CTA's SMEM, and the partner CTA addresses it from
// across the cluster via distributed shared memory addressing (built into
// the multicast PTX form).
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

// Multicast variant: data lands in every CTA in the cluster whose bit is
// set in `mask` (uint16_t, bit i = CTA i in cluster).  `complete_tx` fires
// on the mbarrier at the SAME OFFSET in each destination CTA's SMEM.
__device__ __forceinline__ void tma_2d_load_multicast(
    uint32_t smem_dst, const void* tmap, int x, int y, uint32_t mbar, uint16_t mask
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
        ".multicast::cluster "
        "[%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(smem_dst), "l"(tmap), "r"(x), "r"(y), "r"(mbar), "h"(mask) : "memory");
}

// ── Cluster helpers ─────────────────────────────────────────────────────────

// `%cluster_ctarank`: this CTA's index within its cluster (0..cluster_size-1).
__device__ __forceinline__ int cluster_ctarank() {
    int r;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

// Cluster-wide barrier: every CTA in the cluster must reach this point.
// Used once after mbarrier_init so partner-CTA multicasts (which target
// this CTA's mbarrier) can't fire before init is visible cluster-wide.
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.aligned;\n"
                 "barrier.cluster.wait.aligned;\n" ::: "memory");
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

// ── Matrix descriptor (verbatim from v2) ────────────────────────────────────
//   start | (SBO_enc << 32) | (1 << 46) | (2 << 61)
//   SBO = 8*128 bytes = 1024 → encoded 64; (2 << 61) = SWIZZLE_128B
__device__ __forceinline__ uint64_t make_desc(uint32_t smem_addr) {
    auto enc = [](uint64_t v) { return (v >> 4) & 0x3FFFULL; };
    constexpr uint64_t SBO = 8 * 128;
    return enc((uint64_t)smem_addr)
         | (enc(SBO) << 32)
         | (1ULL << 46)
         | (2ULL << 61);
}

__device__ __forceinline__ uint32_t make_idesc_bf16(int M, int N) {
    uint32_t d = 0;
    d |= (1u << 4);                                    // c_format = F32
    d |= (1u << 7);                                    // a_format = BF16
    d |= (1u << 10);                                   // b_format = BF16
    d |= (((uint32_t)(N >> 3) & 0x3F) << 17);          // n_dim
    d |= (((uint32_t)(M >> 4) & 0x1F) << 24);          // m_dim
    return d;
}

// ── Kernel ──────────────────────────────────────────────────────────────────

template <int BLOCK_N, int BLOCK_K, int NUM_STAGES>
__device__ __forceinline__ void b11_mc_impl(
    const CUtensorMap* A_tmap,
    const CUtensorMap* B_tmap_half,    // box_height = BN/2 (used by multicast)
    __nv_bfloat16* C_ptr,
    int M, int N, int K
) {
    constexpr int BLOCK_M = 128;
    constexpr int MMA_K   = 16;
    constexpr int NUM_WARPS = 4;
    constexpr int TB_SIZE = NUM_WARPS * WARP_SIZE;
    constexpr uint16_t MULTICAST_MASK = 0b11;   // both CTAs in the cluster
    static_assert(BLOCK_N % 2 == 0, "BLOCK_N must be even (cluster split along N)");
    static_assert(BLOCK_K % 64 == 0, "BLOCK_K must be a multiple of 64 for 64-wide K-tiles");
    static_assert(NUM_STAGES >= 2, "NUM_STAGES must be ≥ 2");

    const int tid       = threadIdx.x;
    const int warp_id   = tid / WARP_SIZE;
    const int cta_rank  = cluster_ctarank();   // 0 or 1 within this cluster

    // 2D grid: blockIdx.x = bid_m, blockIdx.y = bid_n.  Cluster pairs share
    // the same bid_n (because the cluster spans the x-axis), so they need
    // the SAME B tile → multicast B works directly.
    const int bid_m  = blockIdx.x;
    const int bid_n  = blockIdx.y;
    const int off_m  = bid_m * BLOCK_M;
    const int off_n  = bid_n * BLOCK_N;

    // Per-CTA N-offset within the shared B tile: CTA 0 owns rows [0, BN/2),
    // CTA 1 owns rows [BN/2, BN).
    constexpr int BN_HALF = BLOCK_N / 2;
    const int my_b_n_off = cta_rank * BN_HALF;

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
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&mma_done_mbar[NUM_STAGES - 1]))
                     : "memory");
        // Publish init+arrive to other threads before they reach __syncthreads.
        asm volatile("fence.mbarrier_init.release.cluster;");
    } else if (warp_id == 1) {
        tcgen05_alloc((uint32_t)__cvta_generic_to_shared(tmem_addr_holder), BLOCK_N);
    }
    __syncthreads();

    // Cluster-wide barrier: every CTA's mbarrier_init must be visible to the
    // partner CTA before any cross-cluster multicast fires `complete_tx` on
    // a partner's mbarrier.  Without this, the partner could fire on an
    // uninitialized mbarrier in this CTA (race).
    cluster_sync();

    const uint32_t taddr = tmem_addr_holder[0];

    // Software mirrors of each mbarrier's internal parity bit.  The hardware
    // flips its own parity on phase completion; we flip ours after WAIT
    // returns so the next WAIT passes the right argument to try_wait.parity.
    uint32_t tile_ready_phase[NUM_STAGES] = {};
    uint32_t mma_done_phase  [NUM_STAGES] = {};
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

// LOAD_TILE for multicast variant:
//   - A: each CTA loads its OWN A (no multicast).
//   - B: each CTA issues HALF of B (rows [my_b_n_off, my_b_n_off + BN/2) along
//     the N axis) with multicast mask = 0b11, so the bytes land in BOTH CTAs'
//     SMEM at the same SMEM offset (offset = my_b_n_off * 128 within the slot).
//   - expect_tx count remains CP_BYTES_PER_TILE: self's A + self's B-half +
//     partner's B-half = full A + full B = CP_BYTES_PER_TILE.
#define LOAD_TILE(slot_, k0_)                                                          \
    do {                                                                                \
        const int _slot = (slot_);                                                      \
        if (warp_id == 0 && elect_sync()) {                                             \
            const uint32_t _mb = (uint32_t)__cvta_generic_to_shared(&tile_ready_mbar[_slot]); \
            _Pragma("unroll")                                                           \
            for (int _k = 0; _k < BLOCK_K / 64; _k++) {                                 \
                const int _off_k = (k0_) + _k * 64;                                     \
                tma_2d_load(A_SMEM_SLOT(_slot) + _k * BLOCK_M * 128,                    \
                            A_tmap, _off_k, off_m, _mb);                                \
                tma_2d_load_multicast(                                                  \
                    B_SMEM_SLOT(_slot) + _k * BLOCK_N * 128 + my_b_n_off * 128,         \
                    B_tmap_half, _off_k, off_n + my_b_n_off, _mb, MULTICAST_MASK);      \
            }                                                                           \
            mbarrier_arrive_expect_tx(_mb, CP_BYTES_PER_TILE);                          \
        }                                                                               \
    } while (0)

#define WAIT_ON_TILE(slot_)                                                       \
    do {                                                                                \
        const int _slot = (slot_);                                                      \
        const uint32_t _mb = (uint32_t)__cvta_generic_to_shared(&tile_ready_mbar[_slot]); \
        mbarrier_wait(_mb, tile_ready_phase[_slot]);                                    \
        tile_ready_phase[_slot] ^= 1;                                                   \
        /* Cluster-scope async-proxy fence: multicast writes from the partner */       \
        /* CTA need to be observed before MMA reads SMEM.                     */       \
        asm volatile("fence.proxy.async.shared::cluster;");                             \
        /* async-proxy → tcgen05 visibility */                                          \
        asm volatile("tcgen05.fence::after_thread_sync;");                              \
    } while (0)

#define MMA_ASYNC(slot_, first_iter_)                                                   \
    do {                                                                                \
        const int _slot = (slot_);                                                      \
        if (warp_id == 0 && elect_sync()) {                                             \
            _Pragma("unroll")                                                           \
            for (int _k1 = 0; _k1 < BLOCK_K / 64; _k1++) {                              \
                _Pragma("unroll")                                                       \
                for (int _k2 = 0; _k2 < 64 / MMA_K; _k2++) {                            \
                    const uint64_t _a = make_desc(                                      \
                        A_SMEM_SLOT(_slot) + _k1 * BLOCK_M * 128 + _k2 * 32);           \
                    const uint64_t _b = make_desc(                                      \
                        B_SMEM_SLOT(_slot) + _k1 * BLOCK_N * 128 + _k2 * 32);           \
                    const bool _accumulate = !(first_iter_) || _k1 > 0 || _k2 > 0;      \
                    tcgen05_mma(taddr, _a, _b, idesc, _accumulate);                     \
                }                                                                       \
            }                                                                           \
            tcgen05_commit(                                                             \
                (uint32_t)__cvta_generic_to_shared(&mma_done_mbar[_slot]));             \
        }                                                                               \
    } while (0)

#define WAIT_ON_MMA(slot_)                                                              \
    do {                                                                                \
        const int _slot = (slot_);                                                      \
        const uint32_t _mb = (uint32_t)__cvta_generic_to_shared(&mma_done_mbar[_slot]); \
        mbarrier_wait(_mb, mma_done_phase[_slot]);                                      \
        mma_done_phase[_slot] ^= 1;                                                     \
    } while (0)

    // ── Main K-iter loop (NS-deep TMA prefetch, 2 MMAs in flight) ───────────
    //
    //   Mirrors hopper/_matmul_h2_s8_smem_wb.cu's WAIT_MMA(1) pattern,
    //   adapted to tcgen05.mma + per-slot mbarriers.
    //
    //   At steady state (after prologue), the inflight resources are:
    //       NS-1 TMA loads pending  (consume SMEM slots {next, next+1, …})
    //       2   MMAs pending        (the just-issued one + the prior one)
    //
    //   Per-iteration dependency graph:
    //       WAIT_ON_TILE(cur)        ← current tile's TMA is done
    //                ↓
    //       MMA_ASYNC(cur, k == 0)   ← issue current MMA (now 2 in flight)
    //                ↓
    //       WAIT_ON_MMA(prev)        ← drain prev MMA → slot `prev` is free
    //                ↓                 (cur MMA still in flight)
    //       LOAD_TILE(prev, k0_nxt)  ← safe to reload slot `prev` for tile k+NS-1
    //
    //   Why this gives 2-MMA overlap: WAIT_ON_MMA targets PREVIOUS, not CURRENT,
    //   so the just-issued MMA keeps running while LOAD_TILE for the NEXT iter's
    //   future tile is dispatched.
    //
    //   First-iter caveat: at k=0 there is no "previous" MMA.  We pre-arrive
    //   each mma_done_mbar at setup so the first WAIT_ON_MMA(prev=NS-1)
    //   succeeds immediately, with no runtime branch.
    //
    const int num_tiles = K / BLOCK_K;

    // Prologue — fill pipeline with NS-1 TMA loads in flight.
    #pragma unroll
    for (int s = 0; s < NUM_STAGES - 1; s++) {
        LOAD_TILE(s, s * BLOCK_K);
    }

    // Main loop — keeps 2 MMAs in flight and reuses the just-drained slot.
    for (int k = 0; k < num_tiles - (NUM_STAGES - 1); k++) {
        const int cur  = k % NUM_STAGES;
        const int prev = (k - 1 + NUM_STAGES) % NUM_STAGES;
        // prev == (k + NS - 1) % NS — i.e. it's also the slot we want to reload.

        WAIT_ON_TILE(cur);
        MMA_ASYNC(cur, /*first_iter=*/(k == 0));
        WAIT_ON_MMA(prev);
        LOAD_TILE(prev, (k + NUM_STAGES - 1) * BLOCK_K);
    }

    // Drain — last NS-1 tiles, no new loads.  Same pattern: each iter issues
    // the current MMA and waits for the previous one to retire.
    #pragma unroll
    for (int d = NUM_STAGES - 2; d >= 0; d--) {
        const int k    = num_tiles - 1 - d;
        const int cur  = k % NUM_STAGES;
        const int prev = (k - 1 + NUM_STAGES) % NUM_STAGES;

        WAIT_ON_TILE(cur);
        MMA_ASYNC(cur, /*first_iter=*/false);
        WAIT_ON_MMA(prev);
    }

    // Final drain — the very last MMA (cur = (num_tiles-1) % NS) is still in
    // flight after the drain loop; wait for it before the epilogue reads TMEM.
    WAIT_ON_MMA((num_tiles - 1) % NUM_STAGES);

#undef LOAD_TILE
#undef WAIT_ON_TILE
#undef MMA_ASYNC
#undef WAIT_ON_MMA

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

    // Phase 1: drain TMEM → SMEM.
    #pragma unroll
    for (int n = 0; n < BLOCK_N; n += 8) {
        float tmp[8];
        uint32_t addr = taddr + ((warp_id * 32) << 16) + n;
        tcgen05_ld_32x32b_x8(addr, tmp);
        tcgen05_wait_ld();

        __nv_bfloat162 packed[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            packed[i] = __floats2bfloat162_rn(tmp[2*i], tmp[2*i+1]);
        }
        *reinterpret_cast<int4*>(&C_sh[my_row][n]) =
            *reinterpret_cast<int4*>(packed);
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
// `__cluster_dims__(2, 1, 1)` groups CTAs in pairs along blockIdx.x.  At this
// stage the kernel body is byte-identical to b8_wb — the cluster grouping is
// purely a launch/scheduling artifact, no cluster-scope sync or shared loads.
// The pair affinity may slightly shift L2 hit patterns (adjacent SMs) and
// occupancy, which is what we want to measure in isolation.
// 2D grid (gridDim.x = grid_m, gridDim.y = grid_n).  Cluster spans x-axis so
// cluster pairs share bid_n (i.e. share the B column) → multicast B works.
#define MAKE_LAUNCHER(BN_, BK_, NS_)                                                \
extern "C" __global__ __launch_bounds__(128, LB_MIN_BLOCKS)                         \
__cluster_dims__(2, 1, 1)                                                            \
void matmul_b11_mc_bm128_bn##BN_##_bk##BK_##_ns##NS_(                                \
    const __grid_constant__ CUtensorMap A_tmap,                                     \
    const __grid_constant__ CUtensorMap B_tmap_half,                                \
    __nv_bfloat16* C_ptr, int M, int N, int K)                                      \
{                                                                                    \
    b11_mc_impl<BN_, BK_, NS_>(&A_tmap, &B_tmap_half, C_ptr, M, N, K);                \
}

// 3 BN × 3 BK × 4 NS = 36 launchers
#define ROW(BN_, BK_) \
    MAKE_LAUNCHER(BN_, BK_, 2) MAKE_LAUNCHER(BN_, BK_, 3) \
    MAKE_LAUNCHER(BN_, BK_, 4) MAKE_LAUNCHER(BN_, BK_, 5)

ROW(64, 64)   ROW(64, 128)   ROW(64, 256)
ROW(128, 64)  ROW(128, 128)  ROW(128, 256)
ROW(256, 64)  ROW(256, 128)  ROW(256, 256)

#undef ROW
#undef MAKE_LAUNCHER
