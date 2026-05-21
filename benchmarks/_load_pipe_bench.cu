// ═══════════════════════════════════════════════════════════════════════════
//   TMA bulk vs cp.async — load throughput micro-benchmark / tutorial
// ═══════════════════════════════════════════════════════════════════════════
//
// Two kernels (`load_tma` / `load_cpa`) with the SAME pipeline structure:
// stream `n_chunks` × CHUNK_BYTES of GMEM per CTA through an NS-deep SMEM
// ring buffer, XOR-accumulating every loaded byte to keep the loads alive
// against dead-code elimination.  Only the LOAD primitive differs:
//
//   load_tma  : single thread issues `cp.async.bulk` (one DMA descriptor
//               per LOAD); waits via per-slot mbarrier with phase parity
//   load_cpa  : all THREADS issue `cp.async.cg` 16-byte loads in parallel;
//               waits via global `cp.async.wait_group N`
//
// PIPELINE (same shape both kernels)
//
//                  ┌─────────┬─────────┬─────────┬─────────┐
//   SMEM slots →   │ slot 0  │ slot 1  │ slot 2  │ slot 3  │   (NS slots)
//                  └─────────┴─────────┴─────────┴─────────┘
//
//   Prologue : issue NS loads, no waits → NS in flight.
//   Steady   : for each next chunk k:
//                wait oldest → consume → re-issue same slot with chunk k.
//              (in-flight count stays at NS)
//   Drain    : consume the last NS chunks; no new loads.
//
// Deeper NS = more loads in flight = more latency hidden by GMEM bandwidth.
//
// READ-ORDER: skim PTX wrappers, then read `load_tma_impl` end-to-end, then
// `load_cpa_impl` and notice the differences.

#include <stdint.h>
#include <cuda_runtime.h>

// THREADS is now a template parameter (TPB) — see kernel signatures.

// ─── PTX wrappers ──────────────────────────────────────────────────────────

// mbarrier: shared 64-bit object with an arrival counter, an expected-tx
// (byte) counter, and a phase bit that flips when both counters hit zero.
__device__ __forceinline__ void mbarrier_init(uint32_t mb, int arrival_count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(mb), "r"(arrival_count));
}

// Spin until the mbarrier's phase bit equals `phase`.  We reuse each
// mbarrier across iterations, so the phase ping-pongs 0,1,0,1,... and the
// caller flips its own expectation after each wait.
__device__ __forceinline__ void mbarrier_wait(uint32_t mb, uint32_t phase) {
    asm volatile(
        "{\n\t .reg .pred P;\n\t"
        "WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
        "@P bra DONE_%=;\n\t"
        "bra WAIT_%=;\n\t"
        "DONE_%=:\n\t"
        "}" :: "r"(mb), "r"(phase) : "memory");
}

// "I'm arriving AND `bytes` of async-tx data will land here before the
// phase completes."  cp.async.bulk decrements the tx counter as bytes flow.
__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t mb, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(mb), "r"(bytes) : "memory");
}

// TMA bulk (1D linear) — single-instruction GMEM→SMEM copy.  No CUtensorMap
// needed for the linear flavor.  Requires 16-B alignment on src/dst/size.
__device__ __forceinline__ void cp_async_bulk(
    uint32_t smem_dst, const void* gmem_src, uint32_t bytes, uint32_t mbar
) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        :: "r"(smem_dst), "l"(gmem_src), "r"(bytes), "r"(mbar) : "memory");
}

// Per-thread 16-byte GMEM→SMEM async load.  `.cg` = bypass L1, go through
// L2 — the right choice for streaming reads with no reuse.
__device__ __forceinline__ void cp_async_16B(uint32_t smem_dst, const void* gmem_src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_dst), "l"(gmem_src) : "memory");
}

// `cp.async.wait_group N` = "wait until at most N commits remain pending"
// (FIFO).  Arg must be a compile-time literal — use `"n"` constraint.
#define CP_ASYNC_COMMIT() asm volatile("cp.async.commit_group;\n" ::: "memory")
#define CP_ASYNC_WAIT(N)  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory")


// ═══════════════════════════════════════════════════════════════════════════
//   Kernel 1: TMA bulk
// ═══════════════════════════════════════════════════════════════════════════
//
// LOAD = single instruction issued by thread 0.  All other threads idle
// during LOAD; the hardware DMA does the data movement out of band.
// Sync = one mbarrier per slot, with phase parity.

template <int CHUNK_BYTES, int NS, int TPB>
__device__ __forceinline__ void load_tma_impl(
    const float* in, float* out, int n_chunks
) {
    constexpr int CHUNK_F32 = CHUNK_BYTES / 4;
    constexpr int F32_PER_THREAD = CHUNK_F32 / TPB;

    extern __shared__ __align__(128) char smem[];
    __shared__ uint64_t mbar[NS];

    // Init one mbarrier per slot, arrival_count=1 (the TMA-issuing thread).
    if (threadIdx.x < NS) {
        uint32_t mb = (uint32_t)__cvta_generic_to_shared(&mbar[threadIdx.x]);
        mbarrier_init(mb, 1);
    }
    __syncthreads();

    const float* in_base = in + blockIdx.x * (n_chunks * CHUNK_F32);
    uint32_t phase[NS] = {};   // expected next-phase per slot (ping-pongs 0/1)
    float    acc       = 0.f;  // per-thread accumulator; final store keeps loads alive

    // ── Prologue ──  thread 0 issues NS loads.
    if (threadIdx.x == 0) {
        for (int s = 0; s < NS; s++) {
            uint32_t mb       = (uint32_t)__cvta_generic_to_shared(&mbar[s]);
            uint32_t smem_dst = (uint32_t)__cvta_generic_to_shared(smem + s * CHUNK_BYTES);
            cp_async_bulk(smem_dst, in_base + s * CHUNK_F32, CHUNK_BYTES, mb);
            mbarrier_arrive_expect_tx(mb, CHUNK_BYTES);
        }
    }

    // ── Unified loop: wait → consume → conditionally re-issue ──
    // Runs n_chunks iterations.  First NS chunks of WAIT correspond to the
    // prologue loads; last NS iterations have no replacement issue (drain).
    // Per-slot mbarriers let us interleave drains and reloads cleanly —
    // each slot's wait is independent of the others.
    for (int k = 0; k < n_chunks; k++) {
        int slot = k % NS;
        uint32_t mb = (uint32_t)__cvta_generic_to_shared(&mbar[slot]);

        // Wait for THIS slot's load to land.
        mbarrier_wait(mb, phase[slot]);
        phase[slot] ^= 1;

        // Consume: each thread XORs every THREADS'th u32 of the slot.
        // Interleaved layout → warp reads land on 128 contiguous bytes
        // (bank-conflict-free under SMEM's 32-way bank striping).
        float* sm = (float*)(smem + slot * CHUNK_BYTES);
        #pragma unroll
        for (int i = 0; i < F32_PER_THREAD; i++) {
            acc += sm[threadIdx.x + i * TPB];
        }

        // Re-issue same slot with next-but-NS-ahead chunk, if any.
        int next = k + NS;
        if (next < n_chunks && threadIdx.x == 0) {
            uint32_t smem_dst = (uint32_t)__cvta_generic_to_shared(smem + slot * CHUNK_BYTES);
            cp_async_bulk(smem_dst, in_base + next * CHUNK_F32, CHUNK_BYTES, mb);
            mbarrier_arrive_expect_tx(mb, CHUNK_BYTES);
        }
    }

    out[blockIdx.x * TPB + threadIdx.x] = acc;
}


// ═══════════════════════════════════════════════════════════════════════════
//   Kernel 2: cp.async.cg
// ═══════════════════════════════════════════════════════════════════════════
//
// LOAD = all 128 threads issue 16-B loads (CHUNK_BYTES / 2048 instructions
// per thread).  Sync = global FIFO commit-group counter — every LOAD ends
// with commit_group, and wait_group(N) drains until ≤ N remain.
//
// Because wait_group's depth is global (not per-slot), drain phase needs
// a staircased argument — hence the explicit steady + drain split.

template <int CHUNK_BYTES, int NS, int TPB>
__device__ __forceinline__ void load_cpa_impl(
    const float* in, float* out, int n_chunks
) {
    constexpr int CHUNK_F32       = CHUNK_BYTES / 4;
    constexpr int F32_PER_THREAD  = CHUNK_F32 / TPB;
    constexpr int LDS_PER_THREAD  = CHUNK_BYTES / (TPB * 16);
    static_assert(LDS_PER_THREAD * TPB * 16 == CHUNK_BYTES,
                  "CHUNK_BYTES must be a multiple of TPB*16");

    extern __shared__ __align__(128) char smem[];
    const uint32_t SMEM = (uint32_t)__cvta_generic_to_shared(smem);

    const float* in_base = in + blockIdx.x * (n_chunks * CHUNK_F32);
    float acc = 0.f;

    // ── Prologue ──  all threads cooperate to issue NS commit groups.
    for (int s = 0; s < NS; s++) {
        const char* src  = (const char*)(in_base + s * CHUNK_F32);
        uint32_t    dst0 = SMEM + s * CHUNK_BYTES + threadIdx.x * 16;
        #pragma unroll
        for (int i = 0; i < LDS_PER_THREAD; i++) {
            cp_async_16B(dst0 + i * TPB * 16, src + i * TPB * 16);
        }
        CP_ASYNC_COMMIT();
    }

    // ── Steady state ──  wait_group(NS-1) drains exactly one group / iter.
    for (int k = NS; k < n_chunks; k++) {
        int slot = (k - NS) % NS;
        CP_ASYNC_WAIT(NS - 1);
        __syncthreads();  // wait_group is per-thread; sync so all warps see SMEM

        // Consume.
        float* sm = (float*)(smem + slot * CHUNK_BYTES);
        #pragma unroll
        for (int i = 0; i < F32_PER_THREAD; i++) {
            acc += sm[threadIdx.x + i * TPB];
        }

        // Re-issue this slot with chunk k.
        const char* src  = (const char*)(in_base + k * CHUNK_F32);
        uint32_t    dst0 = SMEM + slot * CHUNK_BYTES + threadIdx.x * 16;
        #pragma unroll
        for (int i = 0; i < LDS_PER_THREAD; i++) {
            cp_async_16B(dst0 + i * TPB * 16, src + i * TPB * 16);
        }
        CP_ASYNC_COMMIT();
    }

    // ── Drain ──  wait for ALL remaining cp.async to land in one shot,
    // then consume the last NS slots in order.  (We could staircase
    // wait_group depth instead, but it requires constexpr args and adds
    // ugly template recursion for negligible savings in this short phase.)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    #pragma unroll
    for (int d = 0; d < NS; d++) {
        int slot = (n_chunks - NS + d) % NS;
        float* sm = (float*)(smem + slot * CHUNK_BYTES);
        #pragma unroll
        for (int i = 0; i < F32_PER_THREAD; i++) {
            acc += sm[threadIdx.x + i * TPB];
        }
    }

    out[blockIdx.x * TPB + threadIdx.x] = acc;
}


// ═══════════════════════════════════════════════════════════════════════════
//   Launcher instantiations  (kernel pair per (CHUNK_BYTES, NS, TPB))
// ═══════════════════════════════════════════════════════════════════════════

#define MAKE_PAIR(CB, NS_, TPB_)                                                       \
extern "C" __global__ __launch_bounds__(TPB_, 1)                                       \
void load_tma_cb##CB##_ns##NS_##_t##TPB_(const float* in, float* out, int n) {         \
    load_tma_impl<CB, NS_, TPB_>(in, out, n);                                          \
}                                                                                      \
extern "C" __global__ __launch_bounds__(TPB_, 1)                                       \
void load_cpa_cb##CB##_ns##NS_##_t##TPB_(const float* in, float* out, int n) {         \
    load_cpa_impl<CB, NS_, TPB_>(in, out, n);                                          \
}

// 128-thread instantiations — original sweep.
#define ROW128(CB) MAKE_PAIR(CB, 2, 128) MAKE_PAIR(CB, 4, 128) MAKE_PAIR(CB, 8, 128)
ROW128(2048)
ROW128(4096)
ROW128(8192)
ROW128(12288)
ROW128(16384)
ROW128(20480)
ROW128(24576)
ROW128(28672)
ROW128(32768)
ROW128(36864)
ROW128(40960)

// 256-thread instantiations — NS=4 only, chunks ≥ 4 KB (cp.async needs ≥ TPB*16).
#define ROW256(CB) MAKE_PAIR(CB, 4, 256)
ROW256(4096)
ROW256(8192)
ROW256(12288)
ROW256(16384)
ROW256(20480)
ROW256(24576)
ROW256(28672)
ROW256(32768)
ROW256(36864)
ROW256(40960)

#undef ROW128
#undef ROW256
#undef MAKE_PAIR
