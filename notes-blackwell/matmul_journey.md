# Blackwell Matmul Journey — How b8_wb Was Built

A step-by-step walk through how each kernel in the `mymatmul/gpu/blackwell/`
sequence builds on the previous one to land at b8_wb (~870 TFLOPS at
8192³ BF16, ~40% of B200 peak). Use this as the "what is this code doing
and why" reference when re-reading the kernels.

The reference is gau-nernst's [B200 matmul series](https://gau-nernst.github.io/tcgen05/);
our progression mirrors his v0 through v3. Performance side-by-side:

| Our kernel | gau-nernst | What it adds                              | 8192³ TFLOPS |
|------------|-----------|-------------------------------------------|--------------|
| b1_tc5     | v1a/b     | First working tcgen05.mma                 | ~250         |
| b2_ms      | (part of v3) | cp.async multi-stage                   | ~400         |
| **b5_tma** | **v2a/b** | TMA + 128B-swizzled SMEM                  | 757          |
| b6_ms      | (part of v3) | + multi-stage TMA prefetch (1 MMA flight) | 978       |
| **b7_msa** | **v3**    | + 2 MMAs in flight (`WAIT_MMA(prev)`)     | 1092         |
| b8_wb      | (v3 epilogue) | + SMEM-staged coalesced write-back    | 1087 (~wash) |
| **b12_ws** | **v4**    | + warp specialization (TMA / MMA warps)   | **1148**     |
| b13_ws7    | —         | b12 minus the SMEM-staged epilogue        | 1154 (~wash) |
| **b17_hoist** | —      | + MMA descriptors hoisted above WAIT      | **1156**     |

Past b12 there's a clear path to v5 (dual-SM, ~+10%), v6 (persistent grid,
~+8%), v7 (tweaks ~+3%). Those are sketched at the end as "what's next."

The wider 1024-step sweep (see "Numbers summary" at the bottom) shows
**b12_ws is the genuine step forward** with a consistent +6-8% over b8 across
all sizes, while **b13_ws7 is within noise of b12** — keeping or dropping the
SMEM-staged epilogue doesn't matter much at our problem sizes.

Numbers above are from `bench.py` with the per-launch overhead (B-transpose,
descriptor build) cached out — they reflect kernel-only time. cuBLAS BF16
sits around 1700–1800 TFLOPS on this hardware, so b12_ws is ~65% of cuBLAS.

---

## The four moving parts

Every kernel in this series has the same four operations in its K-loop:

```
┌────────────────┐   ┌────────────────┐   ┌────────────────┐
│   LOAD_TILE    │   │   MMA_ASYNC    │   │   EPILOGUE     │
│                │   │                │   │                │
│ GMEM A,B → SMEM│ → │ SMEM → TMEM    │ → │ TMEM → GMEM C  │
│ (TMA bulk DMA) │   │ (tcgen05.mma)  │   │                │
└────────────────┘   └────────────────┘   └────────────────┘
```

The journey is about overlapping these three phases more and more aggressively.

---

## b5_tma — TMA + 128B-swizzled SMEM (the foundation)

**Goal:** get a *working* TMA-based matmul that uses the SWIZZLE_128B SMEM
layout the MMA descriptor expects.

**Key concept:** the MMA reads SMEM via a 64-bit **matrix descriptor** that
encodes a base address, a stride, and a swizzle mode. TMA writes SMEM with
matching swizzle. If both agree on SWIZZLE_128B, the MMA reads correctly
without any software shuffling.

**Structure:**
```cpp
for (k = 0; k < num_tiles; k++) {
    LOAD_TILE(slot, k * BLOCK_K)   // TMA bulk → SMEM, signals mbarrier
    WAIT_ON_TILE(slot)             // wait for mbarrier
    MMA_ASYNC(slot, k == 0)        // tcgen05.mma sequence, accumulates to TMEM
    WAIT_ON_MMA(slot)              // wait for MMA mbarrier
}
EPILOGUE: per-thread TMEM→GMEM stores
```

Single-stage SMEM ring buffer (NS=1). The kernel waits on each LOAD, runs
MMA, waits on MMA, then loads next. Zero overlap.

**Synchronization primitive: mbarrier.** Each ring-buffer slot has:
- `tile_ready_mbar[s]` — fires when TMA bytes have landed
- `mma_done_mbar[s]` — fires when tcgen05.mma sequence has retired

These are reusable across iterations via the auto-reset phase-parity bit (see
the [load-bench-report sidebar](./load_bench_report.md#sidebar-how-mbarrier-phase-parity-works)
for how this works).

---

## b6_ms — Multi-stage TMA prefetch (1 MMA in flight)

**Goal:** overlap *next-tile's load* with *current tile's MMA*.

**Change:** the SMEM ring buffer grows to `NS` slots (autotuned 2–5). The
main loop looks like:

```cpp
// Prologue: fill NS-1 loads in advance
for (s = 0; s < NS - 1; s++)
    LOAD_TILE(s, s * BLOCK_K);

// Steady state: 1 MMA always in flight while next load fires
for (k = 0; k < num_tiles - (NS - 1); k++) {
    cur  = k % NS;
    nxt  = (k + NS - 1) % NS;
    WAIT_ON_TILE(cur);            // current tile ready
    LOAD_TILE(nxt, (k+NS-1)*BLOCK_K);  // start next load early
    MMA_ASYNC(cur, k == 0);
    WAIT_ON_MMA(cur);
}
```

At steady state: **NS-1 TMA loads in flight + 1 MMA in flight**. Latency
hiding: while the MMA crunches `cur`, the GMEM controller is already
fetching `cur+NS-1`.

**This is the first big win** — going from "wait, load, wait, MMA" to "load
while MMA runs" typically buys 15–20% TFLOPS.

---

## b7_msa — Two MMAs in flight (the WAIT_MMA(prev) pattern)

**Goal:** overlap *MMA retirement* with *next MMA's issue* (and with the
load).

**The trick:** in b6, the `WAIT_ON_MMA(cur)` blocks immediately after issuing
the current MMA. That kills MMA-side overlap — at any moment only one MMA is
in the TC pipeline. b7 *waits for the PREVIOUS MMA* instead:

```cpp
for (k = 0; k < num_tiles - (NS - 1); k++) {
    cur  = k % NS;
    prev = (k - 1 + NS) % NS;     // last iter's MMA slot

    WAIT_ON_TILE(cur);
    MMA_ASYNC(cur, k == 0);       // issue current MMA — now 2 in flight: prev + cur
    WAIT_ON_MMA(prev);            // drain prev → that slot is free
    LOAD_TILE(prev, ...);         // reuse the just-drained slot
}
```

At steady state: **NS-1 TMA loads + 2 MMAs in flight**. The 2-MMA depth lets
the TC engine pipeline two operations: while `cur` is doing its MAC work,
`prev` is in retirement / TMEM write-back.

**Iter-0 boundary trick:** there's no "previous" MMA at k=0. We pre-arrive
`mma_done_mbar[NS-1]` once at setup, so the first `WAIT_ON_MMA(prev=NS-1)`
returns immediately without a branch. See the b7/b8 setup comment for the
full hardware story (arrival counter, parity flip).

**Performance:** ~870 TFLOPS at 8192³. ≈ gau-nernst v3.

---

## b8_wb — SMEM-staged coalesced write-back epilogue

**Goal:** fix the *epilogue* memory access pattern.

**Problem in b7's epilogue:** each lane wrote 16 B directly to its own GMEM
row → 32 lanes of a warp hit 32 separate cache lines. Uncoalesced. The
epilogue was a small but real chunk of total kernel time.

**Solution:** stage the C tile into SMEM first (reusing the A/B ring-buffer
region, which is dead after MMA drain), then have 128 threads cooperatively
stream it to GMEM in coalesced 16-B chunks (32 lanes per warp → 1 cache line
per warp).

```
phase 1:  TMEM → SMEM (per-lane reads from TMEM, write own row of SMEM)
__syncthreads()
phase 2:  SMEM → GMEM (flatten BM×BN, 128 threads each store 8-BF16 chunks)
```

SMEM layout: `C_sh[BM][BN + 8]` — the **+8 BF16 row pad** breaks the
128-B-aligned row stride that would otherwise cause 32-way bank conflicts on
the per-lane phase-1 writes.

**Performance:** marginal direct impact on the headline number (~870
TFLOPS), but the epilogue cost no longer scales adversely with BN, making
this kernel the cleanest baseline for everything downstream.

---

## Anatomy of b8_wb — A guided re-read

The file is ~485 lines. To re-read with maximum understanding, walk through
in this order:

### 1. PTX wrappers (lines ~40–130)

Small inline helpers around each PTX instruction we use. The interesting ones:
- `mbarrier_init`, `mbarrier_wait`, `mbarrier_arrive_expect_tx` — the
  synchronization primitives
- `tma_2d_load` — `cp.async.bulk.tensor.2d` with mbarrier complete_tx
- `tcgen05_alloc`/`_mma`/`_commit`/`_dealloc`/`_ld_32x32b_x8`/`_wait_ld` —
  the tensor-core engine PTX
- `make_desc`, `make_idesc_bf16` — bit-packing for the MMA matrix and
  instruction descriptors

### 2. Kernel template signature (line ~160)

```cpp
template <int BLOCK_N, int BLOCK_K, int NUM_STAGES>
__device__ __forceinline__ void b8_wb_impl(
    const CUtensorMap* A_tmap,    // host-built TMA descriptor for A
    const CUtensorMap* B_tmap,    // host-built TMA descriptor for B
    __nv_bfloat16* C_ptr,
    int M, int N, int K);
```

`BLOCK_M = 128` is fixed; `BLOCK_N, BLOCK_K, NUM_STAGES` are the autotune
knobs. The kernel is *templated* per (BN, BK, NS) — the macro `MAKE_LAUNCHER`
at the bottom instantiates one symbol per (BN, BK, NS) combination.

### 3. SMEM layout (lines ~190–200)

```cpp
A[NS][BLOCK_K / 64][BLOCK_M][64]    // BF16, 128B-swizzled per (BM, 64) tile
B[NS][BLOCK_K / 64][BLOCK_N][64]    // BF16, 128B-swizzled per (BN, 64) tile
```

Total: `NS × (BM + BN) × BK × 2` bytes. The ring buffer holds A and B
side-by-side; each stage gets contiguous A slot then contiguous B slot.

#### Why the literal `64`?

The rightmost `[64]` is **the K-width of one TMA sub-tile**, locked to
SWIZZLE_128B. The math:

```
128-byte swizzle row ÷ 2 bytes-per-BF16 = 64 BF16 elements
```

So one swizzled row holds exactly 64 BF16 values — that's what the MMA
descriptor's `SWIZZLE_128B` knows how to decode. If we used a different
K-width here, the swizzle pattern would mis-align and the MMA would read
garbage.

`BLOCK_K` can be 64, 128, or 256 (autotuned), but it must be a *multiple*
of 64 — enforced by `static_assert(BLOCK_K % 64 == 0)`. For BK=128 we
load two 64-wide K-sub-tiles per LOAD_TILE (hence the `[BLOCK_K / 64]`
dimension above).

This 64 is BF16-specific. For other dtypes the constant would change:

| dtype | bytes/elem | swizzled-row width |
|-------|-----------|--------------------|
| **BF16, FP16** | **2** | **64** ← what we use |
| FP8 (e4m3, e5m2) | 1 | 128 |
| TF32 (FP32 in tensor cores) | 4 | 32 |
| INT8 | 1 | 128 |

This is part of a broader trend in modern GPUs: **as the hardware bakes
in more layout/swizzle/instruction primitives, the software has fewer
knobs to tune.** Volta gave you `mma.sync.m16n8k16` and a *register* tile
layout — the kernel chose how to feed it. Hopper introduced TMA and
`wgmma` with SMEM descriptors that demand a specific 128B swizzle.
Blackwell goes further: `tcgen05.mma` operates *out of TMEM* (a dedicated
tensor-memory bank), and the MMA descriptor encodes layout, swizzle, AND
the tile shape — so the kernel mostly has to match the hardware's
expected layout, not choose it. The "64" here is one such hardware-baked
constant: it's not free for us to pick.

### 4. Setup block (lines ~200–230)

The "one-time" section. Read this with the load-bench-report's mbarrier
sidebar fresh:
- `mbarrier_init` each tile_ready and mma_done barrier
- Pre-arrive `mma_done_mbar[NS-1]` to handle the iter-0 boundary
- `fence.mbarrier_init.release.cluster` to publish the init
- `tcgen05_alloc` reserves TMEM rows
- `__syncthreads()` so all warps see the init

### 5. The four event macros (lines ~250–310)

`LOAD_TILE / WAIT_ON_TILE / MMA_ASYNC / WAIT_ON_MMA` — each is one event in
the dependency graph. The K-loop just sequences them.

Worth tracing on paper for one iter:
- What does `LOAD_TILE` actually emit? A TMA bulk per K-sub-tile + one
  `arrive.expect_tx(CP_BYTES_PER_TILE)`.
- What does `MMA_ASYNC` emit? A nest of `tcgen05.mma` calls (one per
  MMA_K=16 wide K-subtile) + a `tcgen05.commit` that queues a deferred
  arrival on `mma_done_mbar[slot]`.

### 6. The K-loop (lines ~340–370)

```cpp
// Prologue: NS-1 TMA loads in flight
for (s = 0; s < NS - 1; s++) LOAD_TILE(s, s * BLOCK_K);

// Main loop: 2 MMAs + (NS-1) loads in flight at steady state
for (k = 0; k < num_tiles - (NS - 1); k++) {
    cur  = k % NS;
    prev = (k - 1 + NS) % NS;
    WAIT_ON_TILE(cur);
    MMA_ASYNC(cur, k == 0);
    WAIT_ON_MMA(prev);
    LOAD_TILE(prev, (k + NS - 1) * BLOCK_K);
}

// Drain: last NS-1 tiles, no replacement loads
for (d = NS - 2; d >= 0; d--) {
    k = num_tiles - 1 - d;
    cur = k % NS; prev = (k - 1 + NS) % NS;
    WAIT_ON_TILE(cur);
    MMA_ASYNC(cur, false);
    WAIT_ON_MMA(prev);
}
WAIT_ON_MMA((num_tiles - 1) % NS);
```

This is the core. Stare at it until the dependency graph clicks.

### 7. Epilogue (lines ~390–460)

Two phases — TMEM→SMEM then SMEM→GMEM with the bank-conflict padding. The
key trick is reusing the (now-dead) A/B SMEM region as the C staging area.

---

## b12_ws — Warp specialization (the v4 step)

**Goal:** overlap the *issue side* of TMA and MMA.

In b8, a single thread (warp 0's elected lane) issued BOTH TMA descriptors
AND tcgen05.mma calls each iteration.  Even though both are async, the
issuer-thread itself spent cycles alternating between roles — fetch a TMA
descriptor, issue it, then fetch an MMA descriptor, issue it, then back.

b12 splits these roles across two dedicated warps:

| Warp | Role | Waits on | Issues |
|------|------|----------|--------|
| 0    | TMA  | `mma_done[slot]` (slot free) | `cp.async.bulk.tensor` + arrive_expect_tx |
| 1    | MMA  | `tile_ready[slot]` (data ready) | `tcgen05.mma` + commit |
| 2,3  | idle during main loop, active in epilogue | — | — |

Each warp runs its own steady-state loop, decoupled via the existing
mbarrier pair.  They can progress concurrently — warp 0 issuing the next
TMA while warp 1 is partway through issuing the current MMA.

**Cross-warp converge at end:** after the MMA warp issues its last
`tcgen05.mma`, it fires ONE more `tcgen05.commit(&all_mmas_done)` — a
deferred arrival that fires when ALL the preceding MMAs from this thread
have retired.  All warps wait on `all_mmas_done` before the epilogue
(which uses all 128 threads as before).

**Bug found during construction:** the LOAD_TILE/MMA_ASYNC macros from b8
had `if (warp_id == 0 && elect_sync())` baked inside.  Calling MMA_ASYNC
from warp 1 turned it into a silent no-op → MMAs never issued → TMA warp
deadlocked.  Fixed by dropping the inner warp gate (the macros are now
called only from inside the right warp's branch).

**Perf at 8192³: 1148 TFLOPS, +6% over b8_wb.** Smaller than gau-nernst's
v3→v4 (+29%) — the headline-Blackwell follow-ons (cta_group::2 MMA,
persistent grid) likely account for most of that remaining gap.

### Resource accounting (the autotune picks the same config for every M)

The b12_ws (and b13/b14) autotune picks **BN=256, BK=64, NS=4** for every
size from 2048 → 8192.  Per-CTA resource use:

| Resource | Used | B200 per-SM cap | Max CTAs/SM |
|----------|------|------------------|-------------|
| **SMEM** (dynamic) | NS·(BM+BN)·BK·2 = **192 KB** | 228 KB | **1 ← binding** |
| Registers (actual from `cuobjdump`) | 31 / thread × 128 = 3968 | 65536 | ~16 |
| Threads | 128 (= 4 warps × 32) | 1024-2048 | many |

So we run **1 CTA per SM**, **limited by SMEM, not registers**.  The
compiler picked a tight 31-regs/thread allocation that leaves the
register file nearly empty — which is why our `b14_smr` (setmaxnreg
register redistribution) was a no-op: there are no spare registers in
any warp to redistribute.

### Why 2 CTAs/SM isn't easily reachable

To fit two CTAs in 228 KB SMEM, each would need ≤ 114 KB.  With
(BM=128, BK=64) the per-stage cost is `(BM + BN) · BK · 2`, so we'd need:

- `NS=4, BN=256` → 192 KB → 1 CTA/SM (current best)
- `NS=2, BN=256` → 96 KB → fits 2 CTAs/SM, but loses pipeline depth
- `NS=4, BN=64` → 96 KB → fits 2 CTAs/SM, but tiny output tile

The autotuner already swept these; the larger tile + deeper pipeline
**at 1 CTA/SM beats both smaller-tile configs that achieve 2 CTAs/SM**.
The pipeline depth and tile size matter more than the occupancy.

### What this implies for future work

- **setmaxnreg redistribution alone is dead** for our kernel — we have
  no surplus registers in any warp.  It only becomes useful with
  `LB_MIN_BLOCKS=2` (forcing 2 CTAs/SM by accepting a smaller tile),
  which we've shown is a losing trade.
- **Future wins must make each CTA's work cheaper or faster**, not pack
  more CTAs in.  This is exactly the angle of **persistent grid** (each
  CTA does multiple output tiles, amortizing setup + improving wave
  utilization) and **dual-SM MMA `cta_group::2`** (two SMs cooperate on
  one MMA, halving the per-SM compute).

---

## b17_hoist — Descriptors above the WAIT (a code-discipline win)

**Goal:** minimize the number of instructions on the critical path
between `mbarrier_wait` returning and the first `tcgen05.mma` firing,
to reduce TC-engine idle gaps.

**Observation from PTX dump of b12_ws:**

```
WAIT_succeeds
xor + st.local.b32             # phase flip + spill
tcgen05.fence::after_thread_sync
[~13 inst of slot-base + descriptor encoding]
setp + tcgen05.mma             # finally the MMA fires
```

There are ~19 instructions between WAIT and first MMA.  The descriptor
encoding (slot base, shr/and/or to pack address into the matrix
descriptor format) only depends on `slot = k % NS`, **not** on the tile
data — so it can be computed any time before MMA issue.  The compiler
doesn't hoist it across the inline-asm `mbarrier.try_wait.parity`
boundary, so we have to do it by hand.

**Change**: precompute all four (A, B) descriptors in a register array
before WAIT.  Post-WAIT path becomes:

```
WAIT_succeeds
xor + st.local.b32
tcgen05.fence
setp + tcgen05.mma             # ~5 inst total
```

**Result (3-run means):**

| Size | b12_ws | b17_hoist | Δ |
|------|--------|-----------|---|
| 2048 |  728   |   730     | +0.3% |
| 3072 | 1070   |  1108     | **+3.6%** ← strongest signal |
| 4096 | 1126   |  1128     | +0.2% |
| 5120 | 1119   |  1125     | +0.6% |
| 6144 | 1155   |  1162     | +0.6% |
| 7168 | 1139   |  1147     | +0.7% |
| 8192 | 1150   |  1156     | +0.4% |

The gain is small but **consistent** — b17 ≥ b12 in every run at every
size.  At 3072 the win is large (and exactly reproducible — three runs
of 1108.2 vs three runs of 1069.6).  This shape's wave pattern (2.18
waves over 132 SMs) puts more iters in a regime where the TC pipeline
genuinely had drained when the WAIT returns, making the post-WAIT
latency directly impact wall-clock.

**Failed companion experiment (b18_tmhoist):**

Tried the same hoist on the TMA warp's `WAIT → LOAD_TILE` path.  No
measurable improvement, and one size (4096) slightly regressed.

Why the asymmetry: the cost model.

| Path | Issue cost | Downstream | "Starvable"? |
|------|-----------|------------|--------------|
| MMA warp's WAIT → tcgen05.mma  | ~1 cycle | TC engine retires in ~30 ns | YES — fast consumer drains its queue |
| TMA warp's WAIT → cp.async.bulk | ~6-10 cycles | TMA DMA takes µs | NO — slow consumer never drains |

Lesson: **hoist matters when the downstream consumer is fast enough to
starve on a few cycles of pre-issue prep**.  TC qualifies; TMA-DMA does
not.  Generalizing "always hoist" is the wrong heuristic — apply it
where the cost model says it'll pay off.

### Second sub-experiment: move the phase flip AFTER commit

Once descriptors were hoisted (b17), the remaining instructions in the
post-WAIT path were `xor + st.local.b32` (phase mirror flip) + fence +
MMA.  The phase flip is software-only state — it's only needed before
the NEXT wait on this slot (NS iterations later), so it could in
principle be moved to after `tcgen05.commit`, shrinking the post-WAIT
path to `fence + MMA`.

Tested as `b19_pflip`.  PTX confirmed the post-WAIT path shrank from
~5 inst (b17) to ~3 inst.  **But the bench result was within noise** —
b19 ≈ b17 across all sizes (3-run means: ±0.4%).

The reason: those 2 saved instructions (`xor + st.local.b32`) have no
data dependency on the fence or the MMA, so the hardware's
instruction-level parallelism was *already* overlapping them with the
fence/MMA issue.  The PTX listed them sequentially but the
ld/st-unit and the TC-issue path are separate; the scheduler can
dispatch them in parallel.

Lesson: **post-PTX-order ≠ post-execution-order.**  Saving instructions
that the hardware was already overlapping for free yields no
wall-clock win.  Removed `b19_pflip` since it added no value over b17.

---

## b20_bkn — Row-major B (skip the pre-transpose)

**Goal:** consume B in its natural PyTorch layout `(K, N)` row-major,
without the per-call `B.t().contiguous()` that b5..b17 all need.  This
gives a strictly faster wrapper at small sizes (where the transpose is a
visible fraction of the latency) and matches what Triton's
`triton_blackwell_kn` kernel does internally.

**Why it isn't trivial:** the tcgen05 MMA needs B in K-major SMEM
layout (K contiguous, N strided) rather than the MN-major layout we'd
been using.  Switching layouts requires both a different *matrix*
descriptor encoding **and** a different *instruction* descriptor — and
the latter is undocumented.

### What changes vs. b17_hoist

| Aspect | b17_hoist (NK-major, transposed B) | b20_bkn (KN-major, row-major B) |
|--------|------------------------------------|---------------------------------|
| Global B layout the user passes in | `(N, K)` — requires `B.t().contiguous()` | `(K, N)` — PyTorch native, no transpose |
| TMA descriptor (B) | `build_tma_2d(B_t, N, K, BN, 64)` | `build_tma_2d(B, K, N, BK, 64)` |
| TMA load coords | `(off_n, k0 + _k*64)` | `(off_n + _n*64, k0)` |
| TMA box | `(BN, 64)` — N outer, K inner | `(BK, 64)` — K outer, N inner |
| Sub-tiles per slot | `BK/64` along K | `BN/64` along N |
| MMA matrix descriptor (B) | `make_desc(addr)` — LBO field = 0 | `make_desc_K_major(addr, BK*128)` — LBO = BK·128 |
| MMA instruction descriptor (idesc) | `0x0840_0490` | `0x0840_8090` (**bit 16 set**) |
| MMA descriptor base advance (per K MMA) | `+_k1·BN·128 + _k2·32` | `+(_kk·16)·128` |
| Wrapper per-call overhead | one `B.t().contiguous()` (kernel call + alloc) | none |

The matrix descriptor's bits 46 ("layout") and 61–62 (swizzle mode 2 =
SWIZZLE_128B) **stay the same** in both modes — the actual K-major
selector is bit 16 of the *instruction* descriptor.  Missing that bit
makes the MMA still read SMEM as MN-major, walking past the slot's
allocation → runtime `illegal memory access`.  Discovered by diffing
Triton-generated PTX for `block_shape=[BK, BN]` vs `block_shape=[BN, BK]`:

```
b17 idesc:    0x0840_0490   bits {4, 7, 10, 22, 27}
Triton idesc: 0x0840_8090   bits {4, 7, 10, 16, 22, 27}   ← bit 16 = K-major B
```

The two matrix-descriptor constants (`4611756662049472512` for A and
`4611756662083026944` for B in K-major) match Triton byte-for-byte after
this fix.

### Results (median TFLOPS, B200, autotuned per size)

|  Size  | b17_hoist | b20_bkn |    Δ    |
|-------:|----------:|--------:|--------:|
|   128  |    0.5    |   0.5   |     ≈   |
|   256  |    3.7    |   3.7   |     ≈   |
|   512  |    29.0   |   28.9  |     ≈   |
|  1024  |   190.7   |  191.2  |  +0.3%  |
|  2048  |   728.5   |  730.4  |  +0.3%  |
|  4096  |  1145.3   | 1147.2  |  +0.2%  |
|  8192  |  1159.6   | 1177.2  |  +1.5%  |

At the kernel level the two are within noise — they do the same number
of MMAs against the same SMEM bytes; only the SMEM access *order*
differs.  The slight 8192 edge for b20 is reproducible across runs but
the per-call wrapper saving (no `B.t().contiguous()`) is the bigger
practical win, especially at small sizes where the transpose was
visible in our earlier `triton_blackwell` debugging.

The autotuner picks the same `(BN, BK, NS) = (256, 64, 4)` from 2048
upward for both — the K-major layout doesn't shift the optimum.

---

## b22_p — Persistent grid, step A (stepping stone, ±1-2%)

**Goal:** First step of the "close the gap to Triton" direction.  Diffing
Triton's PTX showed it allocates 512 cols of TMEM (vs our 256) — not for
a bigger tile, but for **accumulator double-buffering** across consecutive
output tiles in a *persistent* grid (each CTA processes many tiles in a
loop, alternating TMEM halves so tile k's drain overlaps tile k+1's MMA).

This variant is **step A**: convert the grid to persistent shape, but
*without* the 2× TMEM ping-pong.  The point is to land the loop structure
cleanly so step B (`b22_pe`) can drop the overlap on top.

### Structural changes vs b20_bkn

- **Grid**: `(min(num_tiles, NUM_SMS),)` instead of `(num_tiles,)`.
- **Outer loop**: `for (pid = start_pid; pid < num_tiles; pid += num_sms)`
  wraps the entire b20 inner pipeline (TMA prologue + main K-loop, MMA
  K-loop, all_mmas_done converge, TMEM→SMEM→GMEM epilogue).
- **TMEM lifecycle**: `tcgen05_alloc` moved before the outer loop,
  `tcgen05_dealloc` after — TMEM is a CTA-level resource and persists.
- **mbarrier lifecycle**: stays *inside* the outer loop and re-inits every
  tile.  The TMA warp's main-loop arrival counts on `mma_done_mbar[s]`
  are asymmetric across slots (e.g., for K=4096, NS=4: slot 3 gets 16
  TMA waits while slots 0/1/2 get 15 each), so software phase trackers
  drift across tile boundaries without a reset.

Everything else inside the loop body is **byte-identical to b20_bkn**.

### Per-CTA tile counts at our autotune sizes (B200, 148 SMs)

| Size | total tiles | tiles/CTA | wave tail (b20) |
|-----:|------------:|----------:|----------------:|
| 2048 | 128         | 0 or 1    | 1 wave (no tail) |
| 3072 | 288         | 1 or 2    | 94% tail |
| 4096 | 512         | 3 or 4    | 46% tail ← worst |
| 5120 | 800         | 5 or 6    | 41% tail ← worst |
| 6144 | 1152        | 7 or 8    | 78% tail |
| 7168 | 1568        | 10 or 11  | 59% tail |
| 8192 | 2048        | 13 or 14  | 84% tail |

### Results (bench.py, sustained, autotuned both)

| Size | b20_bkn | b22_p  | Δ      |
|-----:|--------:|-------:|-------:|
| 2048 |   728.5 |  728.5 |   0.0% |
| 3072 |  1108.9 | **1132.8** | **+2.2%** |
| 4096 |  1145.9 | **1165.8** | **+1.7%** |
| 5120 |  1144.6 | **1160.6** | **+1.4%** |
| 6144 |  1185.5 |  1176.7 |  −0.7% |
| 7168 |  1169.6 |  1152.8 |  −1.4% |
| 8192 |  1177.6 |  1162.1 |  −1.3% |

The autotuner picks `(BN=256, BK=64, NS=4)` for both kernels at every
size, confirming the comparison is apples-to-apples.

### What predicts the sign of the delta

The natural first guess was **tail-wave utilization** — that persistent
wins when non-persistent's last wave is sparsely populated, because
it spreads work uniformly across all SMs instead of leaving (NUM_SMS −
tail) SMs idle in the final wave.  But the data doesn't support that:

| Size | tail util | tiles/CTA | Δ      |
|-----:|----------:|----------:|-------:|
| 3072 | **95%**   | 1-2       | **+1.7%** ← best tail util, big win |
| 4096 | 46%       | 3-4       | +1.7% |
| 5120 | **41%**   | 5-6       | +0.9% ← worst tail util, smaller win |
| 6144 | 78%       | 7-8       | −0.5% |
| 7168 | 59%       | 10-11     | **−1.5%** ← middling tail util, biggest loss |
| 8192 | 84%       | 13-14     | −1.2% |

There's no monotonic relationship with tail_util.  What **is**
monotonic is **tiles/CTA**: persistent's delta goes from +1.7% at 1-2
tiles/CTA down to −1.5% at 10-11 tiles/CTA, crossing zero around
~6 tiles/CTA.

This fits a different theory: persistent has a **fixed one-time benefit**
(fewer total CTA launches: 148 instead of N) and a **per-tile cost**
(`mbarrier_init` + 2× `__syncthreads` paid in every outer-loop iter).
At small tiles/CTA the per-tile cost is paid 1-4 times and the launch
savings dominate; at large tiles/CTA the per-tile cost compounds 10-14×
and overruns the fixed savings.

(In theory a persistent grid would also gain by hiding the "idle SMs
during the tail wave," but that gain shows up as `tail_util · tile_time`
saved — at most ~one tile-time of headroom — and isn't where the
observed signal sits.)

### What's left for step B (`b22_pe`)

The per-tile overhead dominates at large sizes because **the drain
still serializes against the next tile's MMA**: tile k's TMEM→SMEM→GMEM
drain must finish before tile k+1's first MMA can start, since both
target the same 256-col TMEM region.

Step B doubles the TMEM allocation to 512 cols and flips which half the
MMA writes to per tile.  Then tile k+1's MMA can fire into cols
[256, 512) *while* tile k's drain is still reading from cols [0, 256) —
they touch disjoint hardware (`tcgen05.mma` writes TMEM via the TC
pipeline; `tcgen05.ld` reads via the TMEM-load engine; SMEM C-staging
and GMEM-write port are also disjoint).  That's where the ~150 TFLOPS
gap to Triton actually lives.

Step C (cleanup) would balance the TMA arrival counts so mbarrier_init
can move out of the per-tile body, removing the last bit of per-tile
overhead.  Likely combined with step B since step B restructures the
loop anyway.

### Lesson

Persistent grid on its own (without the cross-tile overlap it enables)
is **a wash** — the tail-wave fix and per-tile overhead approximately
cancel.  The variant is only worth keeping as a stepping stone toward
step B.  Re-confirms the journey-doc observation about gau-nernst v6:
"persistent grid is only a win if you also persistent-schedule the
work" — naive persistent rotates which SMs are idle but doesn't reduce
idle time.

---

## b23 — Dedicated C-staging SMEM (subtile-C, structural prep)

**Goal:** lift C_sh out of the A/B ring-buffer region so a future variant
can have tile k's writeback (read C_sh → write GMEM) run in parallel
with tile k+1's TMA-load (write A/B SMEM).  In b20/b22_p, C_sh was
*aliased* onto the A/B region — fine for one-tile-per-CTA / serial-tile
designs, but blocks any next-tile-TMA-overlaps-this-tile-writeback
scheduling.

### SMEM budget motivation

At BM=128, BN=256, BK=64, NS=4 (our autotune optimum from b20 onward),
a full-width dedicated C_sh would push us past the budget:

| Region | bytes |
|---|---|
| A ring (NS=4) | 64 KB |
| B ring (NS=4) | 128 KB |
| C_sh full BN | ~67 KB |
| **Total** | **~259 KB** ← over B200's ~228 KB cap |

Triton hits the same problem and solves it with `EPILOGUE_SUBTILE=True`
— halve the C store along N, drain BN/2 into C_sh at a time, do that
twice.  C_sh shrinks to ~34 KB and the total fits at 224 KB.  b23 does
the same:

| Region | bytes |
|---|---|
| A ring (NS=4) | 64 KB |
| B ring (NS=4) | 128 KB |
| C_sh half BN  | 34 KB |
| **Total** | **226 KB** ✓ |

(`_MAX_SMEM` bumped from 200 KB → 228 KB in the wrapper.)

### Code shape

Drain + writeback wrap in a `for (half=0..2)` loop:

```cpp
for (int half = 0; half < 2; half++) {
    const int n_tmem_off = half * BLOCK_N_HALF;
    const int n_gmem_off = off_n + half * BLOCK_N_HALF;

    // Phase 1: TMEM cols [n_tmem_off, +BN/2) → C_sh (per-lane row mapping)
    for (n = 0; n < BLOCK_N_HALF; n += 8) { ... }
    __syncthreads();   // cross-warp dependency: phase 2 reads rows phase 1 wrote

    // Phase 2: C_sh → GMEM (flat tid mapping, coalesced 32×16B per warp)
    for (s = 0; s < STORES_PER_HALF; s++) { ... }
    if (half == 0) __syncthreads();   // before reusing C_sh for half 1
}
```

Net change vs b22_p's epilogue: +1 `__syncthreads()` per tile (3 instead
of 2 — the dropped end-of-body sync is replaced by the inter-half sync).

### Results (bench.py, sustained, autotuned per impl)

| Size | b22_p  | b23   | Δ      |
|-----:|-------:|------:|-------:|
| 2048 |  728.5 |  730.4 |  +0.3% |
| 3072 | 1128.9 | 1128.9 |   0.0% |
| 4096 | 1165.5 | 1158.6 |  −0.5% |
| 5120 | 1154.8 | 1145.0 |  −0.9% |
| 6144 | 1176.2 | 1176.2 |   0.0% |
| 7168 | 1150.9 | 1150.9 |   0.0% |
| 8192 | 1162.0 | 1159.4 |  −0.2% |

**b23 is perf-neutral to b22_p — within ±0.5% at every size.**  Both
pick `(BN=256, BK=64, NS=4)` from 2048 up, so this is apples-to-apples.

This commit is a structural-prep step — no perf gain by itself.  The
point is to have C_sh in a region that doesn't alias A/B SMEM, so the
next variant can issue tile k+1's TMA prologue *while* tile k's
writeback warps are still reading C_sh.  That's where the real overlap
lives.

### Why subtile-C is the same pattern Triton uses

In Triton's PTX the C store is exactly two `cp.async.bulk.tensor.2d
.global.shared` calls, each writing BM × BN/2.  Same shape, just async
TMA stores instead of our int4 stores.  Either way, the SMEM budget
math forces splitting C in half when running NS=4 at BN=256 — there
isn't enough on-chip memory to keep the full C tile staged otherwise.

---

## Sidequests (b9_csa, b10_cl, b11_mc, b14_smr)

Three experiments that didn't end up winning, but are recorded for the
lessons they taught:

- **b9_csa** — same kernel as b8, but `cp.async` + manual XOR swizzle
  instead of TMA. Demonstrated:
  - Manual SWIZZLE_128B with `phys_chunk = c ^ (r & 7)` works
  - cp.async sync (`wait_group N`) is *simpler* than TMA's per-slot mbarriers
  - But cp.async has ~3.95 TB/s ceiling vs TMA's ~6.6 TB/s at our tile size
    — so ~10% perf regression
  - See [load_bench_report.md](./load_bench_report.md) for the full microbench

- **b10_cl** — `__cluster_dims__(2, 1, 1)` on b8 with no other changes.
  Demonstrated cluster launches have ~0 overhead by themselves; any future
  cluster-cooperation gain is cleanly attributable.

- **b11_mc** — TMA multicast for B. Demonstrated:
  - `fence.proxy.async.shared::cluster` is mandatory between multicast and
    MMA (silent intermittent corruption at large grids without it)
  - NS≥4 trips a per-cluster concurrent-multicast limit (NS≤3 only)
  - Multicast *alone* (without `cta_group::2`) is a perf regression at large
    sizes because the NS=3 cap costs more than the bandwidth wins

- **b14_smr** — b12_ws + `setmaxnreg.dec/inc` register redistribution
  between the TMA and MMA warps.  Null result: the kernel uses only 31
  regs/thread (compiler-chosen, well under the 255 cap) so there are no
  surplus registers in any warp to redistribute.  setmaxnreg would only
  help if combined with `LB_MIN_BLOCKS=2` (forcing 2 CTAs/SM by accepting
  a smaller tile), which the autotune already shows is a losing trade
  (smaller tile beats higher occupancy in our regime).

---

## What's next (v4–v7 territory)

### Warp specialization (v4)

Instead of one warp issuing both TMA and MMA, dedicate one warp to each:
- **Warp 0**: TMA-issue loop. Owns `LOAD_TILE` and `WAIT_ON_MMA(prev)`
  (drains the slot's MMA so it can reload).
- **Warp 1**: MMA-issue loop. Owns `WAIT_ON_TILE` and `MMA_ASYNC` and
  `WAIT_ON_MMA(prev)`.
- **Warps 2+**: Epilogue.

Why this helps: even though both TMA and MMA are issued by *one thread*, the
*thread itself* still has to flip between the two roles each iteration —
which costs instruction-fetch and branch cycles. With warp specialization,
warp 0 stays in its TMA loop, warp 1 stays in its MMA loop; both proceed
concurrently. Expected gain: ~15–20% (gau-nernst sees v3 939 → v4 1209 ≈
+29%).

Pitfalls: the cross-warp synchronization (TMA warp must signal "tile ready"
to MMA warp; MMA warp must signal "slot free" to TMA warp) uses the same
mbarriers we already have — but the phase parity tracking gets more
involved because each warp has its own view.

### Dual-SM MMA (v5, `cta_group::2`)

Two CTAs in a cluster jointly do one MMA. Each SM does half the MAC work in
parallel. Pairs naturally with the TMA multicast in b11_mc — B is shared
across the cluster (multicast), A is partitioned (each CTA loads its half).
Expected gain: ~+10%.

### Persistent grid (v6)

Each CTA processes multiple output tiles instead of one — eliminates
prologue/drain overhead between tiles and improves tail-wave utilization.
Expected gain: ~+8%.

### Tweaks (v7)

`.L1::no_allocate` on the epilogue stores, register-pressure tuning,
prefetch ordering — small things that compound. Expected gain: ~+3%.

---

## Numbers summary

B200, BF16, square M=N=K, median TFLOPS via `bench.py` with B-transpose +
TMA descriptors cached out of the timed window (so these are kernel-only).

### Wide sweep (1024-step, 3-run means)

| Kernel              | 2048 | 3072 | 4096 | 5120 | 6144 | 7168 | 8192 |
|---------------------|------|------|------|------|------|------|------|
| b8_wb               |  672 |  995 | 1040 | 1044 | 1081 | 1069 | 1088 |
| b12_ws              |  729 | 1070 | 1127 | 1119 | 1155 | 1139 | 1150 |
| b13_ws7             |  731 | 1069 | 1146 | 1097 | 1141 | 1126 | 1154 |
| b17_hoist           |  730 | 1090 | 1129 | 1125 | 1164 | 1149 | 1158 |
| b20_bkn             |  730 | 1110 | 1146 | 1144 | 1182 | 1169 | 1176 |
| b22_p               |  729 | 1129 | 1165 | 1155 | 1176 | 1151 | 1162 |
| b23                 |  730 | 1129 | 1159 | 1145 | 1176 | 1151 | 1159 |
| triton_generic      |  669 |  959 |  980 |  947 |  987 |  968 | 1000 |
| triton_blackwell    |  671 | 1156 | 1254 | 1280 | 1299 | 1308 | 1324 |
| triton_blackwell_kn |  672 | 1204 | 1255 | 1292 | 1305 | 1310 | 1324 |
| cuBLAS BF16         |  883 | 1452 | 1413 | 1456 | 1485 | 1453 | 1453 |

For reference, gau-nernst's v7 reaches ~1316 TFLOPS at 8192³, and cuBLAS BF16
on B200 is in the ~1700–1800 TFLOPS theoretical range.  Our b17 is at ~80%
of cuBLAS at 8192; the canonical Triton Blackwell kernel reaches ~91%.

### Triton Blackwell autotuned configs (for reference)

Triton's autotuner picks the same tile geometry as our b17 at every size,
plus turns on three Blackwell-specific features we haven't fully replicated:

| Size | BM | BN | BK | NS | num_warps | WARP_SPECIALIZE | EPILOGUE_SUBTILE | FLATTEN |
|------|----|----|----|----|----|-----|----|----|
| 2048 | 128 | 256 | 64 | 4 | 4 | **False** | True | True |
| 3072 | 128 | 256 | 64 | 4 | 4 | True | True | True |
| 4096 | 128 | 256 | 64 | 4 | 4 | True | True | True |
| 5120 | 128 | 256 | 64 | 4 | **8** | True | True | True |
| 6144 | 128 | 256 | 64 | 4 | 4 | True | True | True |
| 7168 | 128 | 256 | 64 | 4 | **8** | True | True | True |
| 8192 | 128 | 256 | 64 | 4 | **8** | True | True | True |

**Three Triton features that account for its ~150 TFLOPS lead over our b17:**

1. **`WARP_SPECIALIZE=True`** — same idea as our b12_ws (warp-0 = TMA, warp-1
   = MMA, etc).  Triton turns this off at 2048 because the warp-spec setup
   overhead doesn't amortize at small sizes; we keep it on everywhere.

2. **`EPILOGUE_SUBTILE=True`** — splits the C-store into two N-half writes
   so the NEXT tile's MMA can start *while the current tile's first half is
   still being written to GMEM*.  Software pipelining at the epilogue
   boundary.

3. **`FLATTEN=True`** — Triton-compiler-only knob that flattens the outer
   (persistent tile) loop with the inner (K) loop into a single iteration
   space for scheduling.  Unlocks more aggressive reordering across tile
   boundaries — this is what makes persistent grid actually *win* (our
   naive b15_pg was a serial outer loop and lost perf).

These three together implement the v6-equivalent "persistent + cross-tile
pipelining" that we didn't manage to replicate by hand.  `num_warps=8`
(vs our 4) at large sizes is the only other notable knob — gives more
threads to spread the per-CTA work across.

### K-major B variant (`triton_blackwell_kn`)

Same kernel as `triton_blackwell` but B's tensor descriptor is built over
`(K, N)` directly (no transpose).  Performance is equal or slightly better
than the transposed variant.  Triton's `tl.dot` picks the right MMA
descriptor encoding internally based on which dimension is contiguous —
exactly the abstraction we hit a wall on in our b16_bkn attempt.

We finally cracked it in `b20_bkn` (see section above) by diffing
Triton's PTX: the K-major selector lives at bit 16 of the tcgen05
instruction descriptor, not in the matrix descriptor where we'd been
looking.

### Observations from the wider sweep

**1. Warp specialization is a real win.**  b12_ws vs b8_wb shows a consistent
**+6–8% across all sizes** (not just at large M).  This is the genuine step
forward from the v4 technique.

**2. b13_ws7 (no SMEM-staged epilogue) is a wash, not a win.**  My initial
3-point conclusion that "b13 beats b12" was premature.  With 7 sizes:

- b13 wins at 4096 (+1.7%), 8192 (+0.5%)
- b13 loses at 5120 (-2.4%), 6144 (-1.0%), 7168 (-1.3%)

These deltas are within run-to-run noise (~1-2%).  The SMEM-staging trade-off
(extra `__syncthreads` + TMEM→SMEM hop vs. write-coalescing) breaks roughly
even at our problem sizes.  b13 is kept as a documented experiment but is
not a clear improvement.

**3. Wave quantization dips are visible.**  Look at 5120 (b12: 1124) vs
6144 (b12: 1153) and 7168 (b12: 1140).  The grid at 5120 = (40, 20) = 800
CTAs over B200's 132 SMs = 6.06 waves — the **tail wave has only 8 CTAs**,
6% SM utilization in that tail.  At 6144: 1152 CTAs / 132 = 8.73 waves with
a 96-CTA tail (73% util), so it runs cleaner.  Same kernel, ±3% perf just
from grid arithmetic.  This is what **persistent grid scheduling** (gau-nernst
v6) fixes — instead of one tile per CTA, each CTA loops over multiple tiles,
balancing the work so all SMs stay busy until the very end.

Wave-utilization quick reference for the sweep:

| Size | (grid_m, grid_n) | total CTAs | waves | tail util |
|------|------------------|------------|-------|-----------|
| 2048 | (16, 8)          |  128       | 0.97  | 97% (1 wave) |
| 3072 | (24, 12)         |  288       | 2.18  | 18%  |
| 4096 | (32, 16)         |  512       | 3.88  | 88%  |
| 5120 | (40, 20)         |  800       | 6.06  |  6% ← worst |
| 6144 | (48, 24)         | 1152       | 8.73  | 73%  |
| 7168 | (56, 28)         | 1568       | 11.88 | 88%  |
| 8192 | (64, 32)         | 2048       | 15.52 | 52%  |

---

## Status check (post b22/b23/b24/b25/b26)

After exploring persistent grid (b22_p, neutral-to-mixed), dedicated
C-staging SMEM (b23, structural prep), cluster launch alone (b24_cl,
neutral as expected), and two epilogue micro-optimizations (b25_ep
software-pipelined LDs and b26_w32 single wide LD, both neutral) —
**b20_bkn and b22_p remain our best variants depending on size.**

### Wide sweep, 2048 → 10240, single session, bench.py defaults

| Size  | triton_blackwell | b20_bkn | b22_p  | cublas_bf16 | best ours / cublas |
|------:|-----------------:|--------:|-------:|------------:|:------------------:|
|  2048 |    615.7         | **730.4** |  730.4 |    880.1    |       83%          |
|  3072 |   1159.3         |  1108.9 | **1110.9** |    1381.1    |       80%          |
|  4096 |   1231.4         |  1109.0 | **1127.3** |    1382.8    |       82%          |
|  5120 |   1266.0         |  1106.5 | **1124.3** |    1402.1    |       80%          |
|  6144 |   1269.0         | **1144.4** |  1140.7 |    1456.0    |       79%          |
|  7168 |   1268.8         | **1127.4** |  1115.0 |    1424.2    |       79%          |
|  8192 |   1287.4         | **1134.9** |  1117.3 |    1410.8    |       80%          |
|  9216 |   1283.7         | **1107.8** |  1088.9 |    1397.4    |       79%          |
| 10240 |   1287.3         | **1104.9** |  1091.2 |    1365.4    |       81%          |

### Five observations from this final sweep

1. **b20_bkn ↔ b22_p crossover lives at 5120-6144**, exactly as the
   per-tile-overhead model predicts (tiles/CTA crosses ~6 there).  b22_p
   wins at 3072-5120 (mid-size, few tiles/CTA, fixed-launch-savings
   dominates), b20_bkn wins at 6144+ (more tiles/CTA, per-tile sync
   overhead dominates).

2. **Our best at any size sits at 79-83% of cuBLAS — flat across sizes.**
   No tile parameter we autotune over (BN, BK, NS) closes the gap further.
   This 17-21% headroom IS the structural ceiling of "single-CTA,
   `cta_group::1` MMA, 4-warp design."

3. **At 2048 we beat Triton by 19%.**  Triton's `WARP_SPECIALIZE` setup
   overhead doesn't amortize at this size (Triton autotune disables WS
   at 2048 — see [autotuned-configs table](#triton-blackwell-autotuned-configs-for-reference)).
   Our simpler 4-warp design wins where the kernel-launch + WS-init
   dance is a large fraction of total time.

4. **Triton catches cuBLAS at large sizes** (94% at 10240) without
   `cta_group::2`.  Their persistent + EPILOGUE_SUBTILE + WS combination
   does most of cuBLAS's work.  cuBLAS's residual 6-10% lead over Triton
   at large sizes is almost certainly the 2-CTA cluster MMA.

5. **The ~17-21% gap from us to cuBLAS aligns with the magnitude of
   gau-nernst v4→v5 (= `cta_group::2`).**  Confirms the path forward
   if we want to close that gap.

### Absolute-number drift across sessions (real but doesn't change ratios)

Today's wide-sweep numbers run consistently ~3-5% below earlier journey
sessions for the same kernels — e.g., **b20_bkn at 8192 measures 1135
today vs 1176 in the earlier-recorded wide sweep**.  This is real
session-to-session drift on the shared B200 cluster:

- **Thermal state varies** between sessions (we observed GPUs at
  34-57°C across different times).  Sustained-clock targets shift.
- **Tenant contention on HBM** can vary depending on co-tenant load.
- **Autotuner flip-flops** at large sizes where NS=3 and NS=4 are
  within ~1% — bad measurements during autotune can lock in the wrong
  config.

What stays **stable across sessions** is the *relative* comparison
between implementations within a single bench run: the b20/b22
crossover sits at 5120-6144 in every run, the best-of-ours/cuBLAS
ratio stays 79-83%, and Triton's gap to cuBLAS shrinks with size in
every run.  So **for delta-tracking, run all implementations
together in the same session**; trust the ratios, not the absolute
TFLOPS.

---

## gau-nernst v5/v6/v7 ports + the b20 + cluster experiment

After confirming the ~17-21% structural ceiling above came from the
single-CTA design, we ported gau-nernst's v5/v6/v7 verbatim into our
pycuda plumbing (b30/b31/b32) and built a minimal b20-style "b20 +
cluster" kernel (b33/b34) to isolate the cluster contribution from
the v6/v7 extras.

### What each port adds on top of the previous

- **b30_v5**  — 2-SM cluster + warp-spec TMA/MMA + single tmem buffer.
  Same scope as b33 but with 3D TMA descriptors (one TMA bulk per
  operand per stage) and gau-nernst's epilogue (uncoalesced strided
  writes).
- **b31_v6**  — v5 + persistent grid (148 CTAs, 1 per SM) +
  double-buffered TMEM accumulator + 4 dedicated epilogue warps
  (6 warps total).  TMEM ping-pong lets the next K-loop start MMAing
  while the previous tile's epilogue is still draining its TMEM.
- **b32_v7**  — v6 + cleaner descriptor encoding (`AB_desc` precomputed,
  MMA inner loop only adds the +32-byte K-step) + MMA-warp does the
  TMEM alloc in-line (overlapped with the TMA prologue) + fused
  TMEM→GMEM epilogue (no SMEM staging, direct `cvt.rn.bf16x2` + `st`).

### The minimal "b20 + cluster" — b33 / b34

To pin down how much of the v5 lift comes from *just the cluster*
versus the 3D TMA + everything else, we built two minimal cluster
kernels on top of b20:

- **b33_cl2**    — b20 warp-spec layout, 2D TMA, B taken as (N, K)
  row-major (gau-nernst convention, with the transpose cached by the
  Python wrapper).
- **b34_cl2_kn** — same as b33 but B in (K, N) row-major directly
  (no transpose) — preserving b20's nicer "no transpose required" API.

Concrete changes vs b20 in either variant: ~150 LOC diff covering
(1) TMA path (`.cta_group::2` modifier on the bulk, half-B per CTA,
cluster-wide mbar with init count = CTA_GROUP, cross-CTA mbar
routing via `& 0xFEFFFFFF`); (2) MMA path (`tcgen05.mma.cta_group::2`,
idesc MMA_M = BM*CTA_GROUP, `tcgen05.commit_mcast` for both CTAs);
(3) init/sync (cluster barrier replaces `__syncthreads`);
(4) epilogue (TMEM row addressing `cta_rank * BM + warp_id*32` to read
the cluster-wide tile out of each CTA's local TMEM); (5) grid
mapping (`GROUP_M=2` interleave so the cluster's two CTAs sit on
adjacent M-rows).

### Wide sweep, 4096 → 10240

| Size  | b20_bkn | b34_cl2_kn | b30_v5  | b32_v7  | triton  | cuBLAS  |
|------:|--------:|-----------:|--------:|--------:|--------:|--------:|
|  4096 |  1109   |   1147     |  1167   | **1328**|  1207   | **1328**|
|  5120 |  1106   |   1197     |  1164   |  1305   |  1254   | **1386**|
|  6144 |  1130   |   1202     |  1189   |  1328   |  1268   | **1402**|
|  7168 |  1107   |   1201     |  1172   |  1280   |  1243   | **1380**|
|  8192 |  1111   |   1184     |  1184   |  1228   |  1265   | **1371**|
|  9216 |  1078   |   1150     |  1168   |  1215   |  1258   | **1361**|
| 10240 |  1073   |   1151     |  1071   |  1170   |  1276   | **1369**|

### Five observations from this round

1. **The cluster trick alone is worth +5-7%.**  b34_cl2_kn at ~1150-1200
   vs b20 at ~1080-1130.  About half of the lift is the deeper
   pipeline (NS goes from 4 to 7 because per-stage SMEM drops from
   48 KiB to 32 KiB once B is halved across CTAs); the rest is the
   halved DRAM B-traffic and the 2x-MMA-per-issue effect.

2. **K-major vs MN-major B is API-only, not perf** — b33_cl2 and
   b34_cl2_kn are within ±10 TFLOPS at every shape.  The original
   "K-major + cluster hangs" symptom was 100% the missing
   `.cta_group::2` modifier on `cp.async.bulk.tensor.2d`, not
   anything about the B layout.  Upstream's helpers only templated
   the 3D variant, which is why we missed it adapting b20's 2D path.

3. **v6 → v7 is +15-25 TFLOPS** (b31_v6 ~1180-1190 → b32_v7 ~1280-1320).
   That's the cleaner descriptor encoding + overlapped TMEM alloc +
   fused TMEM→GMEM epilogue.  Not free, but real.

4. **b32_v7 ties cuBLAS at 4096³** (1328 vs 1328) and within 6% at
   5120-6144³.  This is the first time we hit cuBLAS parity on any
   shape with a hand-written kernel.

5. **b32_v7 degrades past 7168**, hitting only 1170 at 10240 vs
   cuBLAS's 1369.  The persistent grid's static `tile_id += NUM_SMS`
   round-robin doesn't load-balance well when `num_tiles / NUM_SMS`
   isn't a clean integer.  Triton stays flat (~1270) across the same
   range because its WS + flatten + epilogue-subtile combination
   adapts better.  v7's "best of small shapes, worst of large" curve
   is the open frontier from here.

### Debugging lesson worth keeping

**`cp.async.bulk.tensor.2d.cta_group::2` is mandatory for cluster
mode.**  Without it, peer-CTA TMA bulks silently fail to advance the
cross-CTA mbar tx-count → hard deadlock with no error message.
Symptom looks identical to "K-major B + cluster doesn't work" and
sent us on a wild-goose-chase port to MN-major B before we found the
real cause.  When porting from gau-nernst's 3D-TMA-only helpers to
2D, this is the line item that's easiest to miss.

---

## b35_sw — chunked CTA swizzle for L2 reuse

Started from a "more stages helps" autotune observation: at NS=4
through NS=7 on b34_cl2_kn at 8192, perf scales +25% (1172 → 1462
in the autotune, ~1184 in the median bench).  Pipeline depth is
still binding — the MMA warp is waiting on `tile_ready` at small
NS.  But what about *large shapes*?

The wide sweep showed b34_cl2_kn and b32_v7 both *degrading* past
~7168, while Triton stayed flat at ~1270 TFLOPS through 10240.  That
points squarely at L2 reuse: at small grids everything fits in L2 so
walk order doesn't matter; at large grids the working set spills and
walk order becomes a major factor.  Triton's autotuner picks
`GROUP_SIZE_M=8` for our shape — a chunked rasterization that keeps
8 M-tile-rows worth of B in L2 at a time before advancing M.

### The change

~15 lines.  Replace b34's N-major-across-one-M-stripe walk:

```cpp
constexpr int GROUP_M = 2;
const int grid_n = N / BLOCK_N;
const int bid_m  = bid / (grid_n * GROUP_M) * GROUP_M + (bid % GROUP_M);
const int bid_n  = (bid / GROUP_M) % grid_n;
```

with Triton's chunked swizzle applied at the **cluster-tile**
granularity:

```cpp
constexpr int GROUP_M_INTRA = CTA_GROUP;   // 2 — cluster pair, fixed
constexpr int GROUP_SIZE_M  = 8;           // cluster-rows per swizzle chunk
const int grid_m = M / BLOCK_M;
const int grid_n = N / BLOCK_N;
const int cluster_id       = bid / GROUP_M_INTRA;
const int which_in_cluster = bid % GROUP_M_INTRA;
const int num_cluster_m    = grid_m / GROUP_M_INTRA;
const int num_cluster_in_group = GROUP_SIZE_M * grid_n;
const int group_id      = cluster_id / num_cluster_in_group;
const int first_clust_m = group_id * GROUP_SIZE_M;
const int gsm        = min(num_cluster_m - first_clust_m, GROUP_SIZE_M);
const int cluster_m  = first_clust_m + (cluster_id % gsm);
const int cluster_n  = (cluster_id % num_cluster_in_group) / gsm;
const int bid_m = cluster_m * GROUP_M_INTRA + which_in_cluster;
const int bid_n = cluster_n;
```

The trick: do the chunked-walk arithmetic on `cluster_id` (each
cluster owns a 2·BM × BN cluster-tile), not on raw `bid`.  That
preserves the cluster's adjacent-M-rows constraint for
`cta_group::2` MMA while letting the global walk order be
L2-friendly.  Cost is one extra divmod per CTA, no other changes.

### Wide sweep 4096 → 16384

| Shape  | b35_sw | b34_kn | b32_v7 | triton | cuBLAS | b35/cuBLAS |
|-------:|-------:|-------:|-------:|-------:|-------:|----------:|
|  4096  | 1166   | 1148   | 1328   | 1209   | 1328   | 88%       |
|  5120  | 1207   | 1187   | 1317   | 1243   | 1386   | 87%       |
|  6144  | **1272** | 1207 | 1328   | 1265   | 1403   | 91%       |
|  7168  | **1268** | 1201 | 1262   | 1251   | 1381   | 92%       |
|  8192  | **1272** | 1184 | 1226   | 1262   | 1371   | 93%       |
|  9216  | **1272** | 1160 | 1213   | 1255   | 1362   | 93%       |
| 10240  | **1281** | 1151 | 1171   | 1276   | 1369   | 94%       |
| 11264  | **1295** | 1077 | 1149   | 1269   | 1362   | **95%**   |
| 12288  | 1286   | 1052   | 1136   | 1267   | 1417   | 91%       |
| 13312  | **1285** | 1032 | 1120   | 1275   | 1357   | **95%**   |
| 14336  | **1296** | 1049 | 1100   | 1273   | 1355   | **96%**   |
| 15360  | **1303** | 1032 | 1102   | 1263   | 1427   | 91%       |
| 16384  | **1300** | 1030 | 1063   | 1260   | 1426   | 91%       |

### Three headline observations

1. **b35_sw is flat ~1270-1300 TFLOPS from 6144 to 16384.**  The
   degradation that hits b34 (-17%) and b32_v7 (-20%) at large sizes
   completely disappears.  b32_v7's persistent-grid static
   `tile_id += NUM_SMS` round-robin can't compete with explicit
   L2-aware scheduling at this granularity — its sophisticated
   structure (TMEM ping-pong, dedicated epilogue warps) doesn't
   help if A/B keep cache-thrashing.

2. **First hand-written kernel of ours to beat Triton.**  At every
   shape ≥ 6144, b35_sw leads Triton by 7-40 TFLOPS.  Triton is also
   flat (~1260-1275), but at a lower steady state — its autotuned
   `GROUP_SIZE_M=8` is the *same* swizzle as ours, so the gap is
   coming from elsewhere (smaller per-stage SMEM lets us go to NS=7;
   Triton's WS adds setup overhead our 4-warp kernel skips).

3. **96% of cuBLAS at 14336 (best ratio so far).**  Up from b20's
   ~80% ceiling.  The full progression for this single output:

   ```
   b20_bkn     ~1110     78%   single CTA, 4 stages
   b30_v5       1184     85%   cluster + 3D TMA + warp-spec
   b32_v7       1100     78%   v5 + persistent + TMEM ping-pong + ws-epi
   b34_cl2_kn   1049     74%   b20 + cluster only (N-major walk)
   b35_sw       1296     96%   b34 + chunked L2 swizzle
   ```

   v7 actually *regresses* at 14336 vs v5 because its persistent
   scheduling assumptions break — confirming that for large shapes,
   **scheduling order > pipeline cleverness**.

### Why the small-shape regression (4096-5120)

At 4096, `grid_m = 32`, `num_cluster_m = 16`.  With `GROUP_SIZE_M=8`
that's exactly 2 swizzle groups in M.  Each group walks all 16
N-tiles before advancing — so the *first* group's 8 M-rows × 16
N-cols = 128 cluster-tiles are scheduled before the *second* group
starts.  At small grids, this concentrates work too tightly in one
region; the SMs at the "second group" SMs spend a long time idle
waiting for the first group to drain.  Triton's WS path handles
this better through dynamic per-tile scheduling.

Likely fix: autotune `GROUP_SIZE_M` per shape.  4 or even 1 may win
at 4096-5120; 8 is right for everything ≥ 6144 in our data.

### What this round confirmed structurally

- **The cluster trick alone is worth a few %**, but **the cluster
  trick + L2 swizzle is worth ~10-15% over b20 across the whole
  range**, with the gain growing with size.
- **L2 walk order matters more than persistent grid + TMEM
  ping-pong for large shapes.**  b32_v7 has all the v6/v7
  machinery but loses to b35_sw at every shape ≥ 8192 because
  scheduling assumptions don't hold.
- **The "more stages helps → memory-latency bound" diagnosis was
  correct, but the actual remediation was different from what I
  initially suggested.**  More stages helps at moderate sizes
  because pipeline depth hides TMA latency.  At large sizes the
  bottleneck shifts to L2 thrash; the swizzle fixes it without
  needing any more pipeline depth.

### Mental model: what `GROUP_SIZE_M=8` actually means

With CTA_GROUP=2 (2-CTA cluster), each "cluster tile" covers
**2 × BM × BN = 256 × 256** of output.  GROUP_SIZE_M=8 means we walk
**8 cluster-tiles = 16 CTA-tiles = 2048 M-rows** before advancing in N.

Trace of the walk for the first group, grid_n=16:

```
cluster_id  cluster_m  cluster_n   bid_m (per CTA)
     0          0          0       0, 1
     1          1          0       2, 3
     ...
     7          7          0       14, 15   ← 16 CTA-rows for n=0 done
     8          0          1       0, 1     ← back to top, n=1
     ...
    15          7          1       14, 15
     ...
   127          7         15       14, 15   ← group 0 done (8 × 16 tiles)
   128          8          0       16, 17   ← group 1 starts
```

### L2 sizing arithmetic

Within one group, the same 16 M-stripes of A are reused for every
N-column.  A working set per group:

```
A working set = GROUP_SIZE_M × CTA_GROUP × BM × K × sizeof(bf16)
              = 8 × 2 × 128 × K × 2 bytes
              = 4096 × K bytes
              = 32 MB at K=8192
```

B200 L2 is 132 MB total.  At GSM=8 we use ~32 MB for A working set,
leaving plenty of headroom.  Larger GSM trades more A reuse for a
bigger working set:

| GSM | A stripes | working set (K=8192) | L2 fit | A reuse pattern |
|-----|-----------|----------------------|--------|-----------------|
|  1  |  2        |  ~4 MB               | yes    | none (N-major)  |
|  4  |  8        |  ~16 MB              | yes    | partial         |
|  8  | 16        |  ~32 MB              | yes    | full            |
| 16  | 32        |  ~64 MB              | yes    | full + headroom |
| 32  | 64        |  ~128 MB             | tight  | spills          |

Below ~4 the swizzle degenerates to N-major (no A reuse).  Above ~16
the working set starts crowding other allocations.  The sweet spot is
shape-dependent — Triton's autotuner picks 8 at most shapes — and an
explicit GSM autotune is the natural next step.
