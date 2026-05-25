// Shared PTX wrappers for gau-nernst-style v5/v6/v7 ports.
//
// Pulled from learn-cuda/02e_matmul_sm100/common.h, trimmed to the helpers
// our ports actually need and adapted to our naming (which already uses
// `mbarrier_init`, etc. in earlier b## files — but those live inside the
// translation units, not a header).

#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda.h>

#ifndef GN_WARP_SIZE
#define GN_WARP_SIZE 32
#endif

namespace gn {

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

__device__ __forceinline__ uint32_t warp_uniform(uint32_t x) {
    uint32_t y;
    asm("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;" : "=r"(y) : "r"(x));
    return y;
}

// ── mbarriers ───────────────────────────────────────────────────────────────

__device__ __forceinline__ void mbarrier_init(int mb, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mb), "r"(count));
}
__device__ __forceinline__ void mbarrier_wait(int mb, int phase) {
    asm volatile(
        "{\n\t .reg .pred P;\n\t"
        "WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
        "@P bra DONE_%=;\n\t"
        "bra WAIT_%=;\n\t"
        "DONE_%=:\n\t"
        "}"
        :: "r"(mb), "r"(phase) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive(int mb) {
    asm volatile("mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                 :: "r"(mb) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mb, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                 :: "r"(mb), "r"(bytes) : "memory");
}

// ── TMA 3D load ────────────────────────────────────────────────────────────

template <int CTA_GROUP = 1>
__device__ __forceinline__ void tma_3d_g2s(
    int dst, const void* tmap_ptr, int x, int y, int z, int mbar
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::%6 "
        "[%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(mbar), "n"(CTA_GROUP)
        : "memory");
}

// ── tcgen05 ────────────────────────────────────────────────────────────────

template <int CTA_GROUP = 1>
__device__ __forceinline__ void tcgen05_alloc(int smem_addr, int n_cols) {
    asm volatile("tcgen05.alloc.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_addr), "r"(n_cols), "n"(CTA_GROUP));
}
template <int CTA_GROUP = 1>
__device__ __forceinline__ void tcgen05_dealloc(int taddr, int n_cols) {
    asm volatile("tcgen05.dealloc.cta_group::%2.sync.aligned.b32 %0, %1;"
                 :: "r"(taddr), "r"(n_cols), "n"(CTA_GROUP));
}
template <int CTA_GROUP = 1>
__device__ __forceinline__ void tcgen05_mma_f16(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc, int enable_d
) {
    asm volatile(
        "{\n\t .reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::%5.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc), "r"(i_desc),
           "r"(enable_d), "n"(CTA_GROUP)
    );
}
template <int CTA_GROUP = 1>
__device__ __forceinline__ void tcgen05_commit(int mbar) {
    asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(mbar), "n"(CTA_GROUP) : "memory");
}
template <int CTA_GROUP = 1>
__device__ __forceinline__ void tcgen05_commit_mcast(int mbar, int16_t cta_mask) {
    asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                 :: "r"(mbar), "h"(cta_mask), "n"(CTA_GROUP) : "memory");
}

// ── SMEM descriptor encoding (from learn-cuda/common.h) ────────────────────

__device__ __host__ __forceinline__ constexpr uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4ULL;
}

}  // namespace gn
