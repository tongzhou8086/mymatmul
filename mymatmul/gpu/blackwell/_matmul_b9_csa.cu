// b9_csa: b8_wb with cp.async + manual 128B-swizzle instead of TMA.
//
// Same SMEM byte layout as b8 (128B-swizzled rows so the MMA descriptor can
// still use SWIZZLE_128B), same 2-in-flight MMA main loop, same SMEM-staged
// write-back epilogue.  Only the LOAD path changes:
//   - TMA bulk loads + per-stage tile_ready mbarriers
//     → cp.async with manual XOR swizzle + global __pipeline_wait_prior counter
//
// Synchronization simplification:
//   - Drop tile_ready_mbar[NS] (no longer needed)
//   - LOAD_TILE: 128 threads each issue `cp.async` of an 8-BF16 chunk to its
//     XOR-swizzled SMEM position; one __pipeline_commit() per call
//   - WAIT_ON_TILE: __pipeline_wait_prior(NS - 2)
//   - MMA completion still uses per-stage mma_done mbarriers (no global
//     counter for tcgen05.mma)
//
// The swizzle the cp.async writes apply matches what TMA's SWIZZLE_128B would
// produce: an 8-row period XOR where the 8-BF16 chunk at logical row r,
// chunk c is stored at physical chunk (c ^ (r & 7)) within the row.  This
// makes the MMA descriptor still see "SWIZZLE_128B" without TMA having to
// produce that pattern.
//
// Same NS-deep prefetch + 2-in-flight MMA main loop as b7/b8.  Main loop body:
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
#include <cuda_pipeline_primitives.h>

#ifndef LB_MIN_BLOCKS
#define LB_MIN_BLOCKS 1
#endif

constexpr int WARP_SIZE = 32;

// ── cp.async helpers ────────────────────────────────────────────────────────

__device__ __forceinline__ void cp_async_16B(uint32_t smem_dst, const void* gmem_src) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_dst), "l"(gmem_src) : "memory");
}

#define CP_ASYNC_COMMIT()  asm volatile("cp.async.commit_group;\n" ::: "memory")
#define CP_ASYNC_WAIT(N)   asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory")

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
__device__ __forceinline__ void b9_csa_impl(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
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
    //   NUM_STAGES SMEM ring-buffer slots.
    //     - Tile loads: tracked by global cp.async commit counter (no per-slot
    //       mbarrier needed). FIFO drain via cp.async.wait_group N.
    //     - MMA completion: still per-slot mbarrier (tcgen05.commit signals it).
    //
    constexpr int A_SLOT_BYTES = BLOCK_M * BLOCK_K * sizeof(__nv_bfloat16);
    constexpr int B_SLOT_BYTES = BLOCK_N * BLOCK_K * sizeof(__nv_bfloat16);

    extern __shared__ __align__(1024) char smem[];
    const uint32_t SMEM_BASE = (uint32_t)__cvta_generic_to_shared(smem);
    #define A_SMEM_SLOT(s_) (SMEM_BASE + (s_) * A_SLOT_BYTES)
    #define B_SMEM_SLOT(s_) (SMEM_BASE + NUM_STAGES * A_SLOT_BYTES + (s_) * B_SLOT_BYTES)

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
    if (warp_id == 0 && elect_sync()) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; s++) {
            mbarrier_init((uint32_t)__cvta_generic_to_shared(&mma_done_mbar[s]), 1);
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
    const uint32_t taddr = tmem_addr_holder[0];

    // Software mirror of each mbarrier's internal parity bit.  The hardware
    // flips its own parity on phase completion; we flip ours after WAIT
    // returns so the next WAIT passes the right argument to try_wait.parity.
    uint32_t mma_done_phase[NUM_STAGES] = {};
    const uint32_t idesc = make_idesc_bf16(BLOCK_M, BLOCK_N);

    // ── Running-pointer / pre-baked SMEM offsets ────────────────────────────
    //   Mirrors hopper/_matmul_h2_s8_smem_wb.cu: collapse the per-cp.async
    //   3-operand address compute (which involves /, %, ^ on tid+_s*128) to
    //   1 add per chunk in the LOAD_TILE inner loop. The integer math runs
    //   once at kernel start; LOAD_TILE then just advances GMEM ptrs by
    //   BLOCK_K elements per call.
    //
    //   A_curr[s] / B_curr[s] : GMEM running pointer for this thread's s-th
    //                            16-byte chunk (initialized to k0 = 0).
    //   A_off[s]  / B_off[s]  : SMEM byte offset within a single stage slot,
    //                            with the 128B XOR swizzle pre-applied.
    constexpr int A_CHUNKS_PT = (BLOCK_M * BLOCK_K / 8) / TB_SIZE;
    constexpr int B_CHUNKS_PT = (BLOCK_N * BLOCK_K / 8) / TB_SIZE;
    static_assert(A_CHUNKS_PT * TB_SIZE * 8 == BLOCK_M * BLOCK_K, "A chunks");
    static_assert(B_CHUNKS_PT * TB_SIZE * 8 == BLOCK_N * BLOCK_K, "B chunks");

    const __nv_bfloat16* A_curr[A_CHUNKS_PT];
    const __nv_bfloat16* B_curr[B_CHUNKS_PT];
    uint32_t A_off[A_CHUNKS_PT];
    uint32_t B_off[B_CHUNKS_PT];

    #pragma unroll
    for (int s = 0; s < A_CHUNKS_PT; s++) {
        const int i   = tid + s * TB_SIZE;
        const int r   = i / (BLOCK_K / 8);
        const int c   = i % (BLOCK_K / 8);
        const int k1  = c / 8;
        const int cc  = c % 8;
        const int pcc = cc ^ (r & 7);
        A_off[s]  = (uint32_t)(k1 * BLOCK_M * 128 + r * 128 + pcc * 16);
        A_curr[s] = A + (off_m + r) * K + c * 8;     // k0 = 0
    }
    #pragma unroll
    for (int s = 0; s < B_CHUNKS_PT; s++) {
        const int i   = tid + s * TB_SIZE;
        const int r   = i / (BLOCK_K / 8);
        const int c   = i % (BLOCK_K / 8);
        const int k1  = c / 8;
        const int cc  = c % 8;
        const int pcc = cc ^ (r & 7);
        B_off[s]  = (uint32_t)(k1 * BLOCK_N * 128 + r * 128 + pcc * 16);
        B_curr[s] = B + (off_n + r) * K + c * 8;     // k0 = 0
    }

    // ── Pipeline event macros ───────────────────────────────────────────────
    // Each macro is one event; the K-loop below reads as the dependency graph.
    //
    //   LOAD_TILE(slot)
    //       All 128 threads issue cp.async 16-byte chunks of A and B into SMEM
    //       slot `slot` using pre-baked SMEM offsets and per-thread running
    //       GMEM pointers. Each call advances the pointers by BLOCK_K — no
    //       explicit k0 arg. Closes the group with commit_group.
    //
    //   WAIT_ON_TILE()
    //       cp.async.wait_group NS-2: drain the OLDEST committed group (FIFO).
    //       Followed by __syncthreads so all warps' loads are visible, and a
    //       tcgen05 fence so the MMA proxy sees the SMEM writes.
    //       (No slot_ argument — the wait is global / FIFO, not per-slot.)
    //
    //   MMA_ASYNC(slot, first_iter)
    //       Issue all K_MMAS tcgen05.mma's consuming SMEM slot `slot`,
    //       accumulating into D (TMEM).  On the very first MMA of the kernel
    //       (first_iter && first_mma), overwrite D instead of accumulating.
    //       Signals mma_done_mbar[slot] when all MMAs have completed.
    //
    //   WAIT_ON_MMA(slot)
    //       Block all threads until MMA_ASYNC(slot, _) has completed.

    // Inner loop is on the issue critical path: hoist all loop-invariants
    // (SMEM slot base, pointer advance constant) and reduce to {compute dst,
    // issue cp.async, advance running ptr} — 2 IADD + 1 cp.async per chunk.
#define LOAD_TILE(slot_)                                                                \
    do {                                                                                \
        const uint32_t _A_base = A_SMEM_SLOT(slot_);                                    \
        _Pragma("unroll")                                                               \
        for (int _s = 0; _s < A_CHUNKS_PT; _s++) {                                      \
            cp_async_16B(_A_base + A_off[_s], A_curr[_s]);                              \
            A_curr[_s] += BLOCK_K;                                                      \
        }                                                                               \
        const uint32_t _B_base = B_SMEM_SLOT(slot_);                                    \
        _Pragma("unroll")                                                               \
        for (int _s = 0; _s < B_CHUNKS_PT; _s++) {                                      \
            cp_async_16B(_B_base + B_off[_s], B_curr[_s]);                              \
            B_curr[_s] += BLOCK_K;                                                      \
        }                                                                               \
        CP_ASYNC_COMMIT();                                                              \
    } while (0)

#define WAIT_ON_TILE()                                                                  \
    do {                                                                                \
        CP_ASYNC_WAIT(NUM_STAGES - 2);                                                  \
        __syncthreads();                                                                \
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
        LOAD_TILE(s);
    }

    // Main loop — keeps 2 MMAs in flight and reuses the just-drained slot.
    for (int k = 0; k < num_tiles - (NUM_STAGES - 1); k++) {
        const int cur  = k % NUM_STAGES;
        const int prev = (k - 1 + NUM_STAGES) % NUM_STAGES;
        // prev == (k + NS - 1) % NS — i.e. it's also the slot we want to reload.

        WAIT_ON_TILE();
        MMA_ASYNC(cur, /*first_iter=*/(k == 0));
        WAIT_ON_MMA(prev);
        LOAD_TILE(prev);
    }

    // Drain — all remaining tiles already loaded; just drain cp.async fully
    // once, then issue the remaining MMAs back-to-back.
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;");

    #pragma unroll
    for (int d = NUM_STAGES - 2; d >= 0; d--) {
        const int k    = num_tiles - 1 - d;
        const int cur  = k % NUM_STAGES;
        const int prev = (k - 1 + NUM_STAGES) % NUM_STAGES;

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

#define MAKE_LAUNCHER(BN_, BK_, NS_)                                                \
extern "C" __global__ __launch_bounds__(128, LB_MIN_BLOCKS)                         \
void matmul_b9_csa_bm128_bn##BN_##_bk##BK_##_ns##NS_(                                \
    const __nv_bfloat16* A, const __nv_bfloat16* B,                                  \
    __nv_bfloat16* C_ptr, int M, int N, int K)                                      \
{                                                                                    \
    b9_csa_impl<BN_, BK_, NS_>(A, B, C_ptr, M, N, K);                                \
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
