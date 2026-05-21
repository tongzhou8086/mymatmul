# TMA bulk vs cp.async — Load throughput on Blackwell B200

A micro-benchmark study isolating the cost of two GMEM→SMEM async load
mechanisms on Blackwell:

- **TMA bulk** (`cp.async.bulk`) — single-thread-issued, hardware DMA
- **cp.async.cg** — per-thread 16-byte async loads issued by all 128 threads

Source: [`benchmarks/_load_pipe_bench.cu`](../../../benchmarks/_load_pipe_bench.cu) +
[`benchmarks/bench_load_pipe.py`](../../../benchmarks/bench_load_pipe.py).

This study was motivated by the ~10% performance gap we observed between
`b7_msa` / `b8_wb` (TMA-based matmuls) and `b9_csa` (a cp.async-based variant
of the same kernel). The microbenchmark isolates the load mechanism so we can
attribute the gap concretely.

---

## 1. Experiment design

### Pipeline shape (identical for both kernels)

Each CTA streams `TOTAL_BYTES_PER_CTA` bytes of GMEM through an `NS`-deep SMEM
ring buffer:

```
              ┌─────────┬─────────┬─────────┬─────────┐
SMEM slots →  │ slot 0  │ slot 1  │ slot 2  │ slot 3  │   (NS = 4 slots)
              └─────────┴─────────┴─────────┴─────────┘
```

Three phases:

| Phase     | What happens                                              |
|-----------|-----------------------------------------------------------|
| Prologue  | Issue `NS` LOADs back-to-back, no waits → NS in flight    |
| Steady    | Per chunk k: wait oldest, consume that slot, re-issue it  |
| Drain     | Consume the last `NS` slots; no new loads                 |

In steady state, exactly `NS` loads are in flight at all times. Deeper `NS` =
more loads in flight = more latency hidden by GMEM bandwidth.

### A note on TMA flavors

PTX exposes **two** TMA variants with very different setup costs:

| Flavor | PTX                                | Needs CUtensorMap? | What it can do |
|--------|------------------------------------|---------------------|----------------|
| 1D linear | `cp.async.bulk`                 | **No**              | Contiguous byte range — just src/dst pointers + size |
| Tensor    | `cp.async.bulk.tensor.{1..5}d`  | **Yes**             | N-dim tile, per-dim strides, swizzle mode, OOB fill |

The 128-byte `CUtensorMap` struct (built on the host via
`cuTensorMapEncodeTiled`) encodes the tensor's base pointer, dimensions,
strides, tile shape, swizzle mode (NONE / 32B / 64B / 128B), and
out-of-bounds fill behavior. It's passed to the kernel as
`const __grid_constant__ CUtensorMap A_tmap` and lives in constant memory.

Our **matmul kernels** (`b5_tma`, `b6_ms`, `b7_msa`, `b8_wb`) use the *tensor*
flavor because they need 2D tile coordinates and 128B SMEM swizzle (so the
MMA descriptor can decode the layout). This microbenchmark uses the *linear*
flavor — it's a 1D streaming copy with no swizzle, so no descriptor is
needed. Both flavors share the same underlying DMA engine and mbarrier
sync mechanism, so the bandwidth measurements here transfer directly to
matmul tile loads (a 16 KB matmul A-sub-tile is the same 16 KB of HBM
traffic whether routed through `bulk` or `bulk.tensor`).

### The one difference that matters

Everything else is identical between the two kernels — same chunk size, same
SMEM ring buffer, same consume step, same writeback. Only the LOAD primitive
differs:

| Kernel       | Who issues               | How                                          | Sync                                       |
|--------------|--------------------------|----------------------------------------------|--------------------------------------------|
| `load_tma`   | 1 thread (`tid == 0`)    | 1× `cp.async.bulk` per LOAD                  | per-slot mbarrier + `mbarrier.try_wait`    |
| `load_cpa`   | All 128 threads          | N× `cp.async.cg 16B` per thread per LOAD     | global FIFO via `cp.async.wait_group N`    |

For a 16 KB chunk on a 128-thread CTA:
- TMA issues **1 instruction** per CTA per LOAD (one DMA descriptor).
- cp.async issues **8 instructions per thread × 128 threads = 1024
  instructions** per CTA per LOAD.

### Sidebar: how mbarrier phase parity works (and why TMA's loop is unified)

TMA's sync primitive is the mbarrier — a 64-bit shared-memory object that
the hardware manages. Each slot has its own mbarrier, and we *reuse* the
same mbarrier across many K-iterations. The mechanism that makes reuse
cheap is **phase parity**.

Conceptually the mbarrier packs three fields into 8 bytes:

```
struct mbarrier {
    uint  arrival_count;      // counts down as threads arrive
    uint  tx_count;           // counts down as async-tx bytes land
    bit   parity;             // hardware-managed flip-flop
};
```

When BOTH counters hit zero, the hardware **atomically**:

1. Flips `parity` (the bit inside the mbarrier).
2. Resets `arrival_count` back to the value passed at `mbarrier_init`.
3. Resets `tx_count` to 0, ready for the next `expect_tx` call.

All three happen in one cycle. That's the "auto-reset" — no software
intervention needed to recycle a slot's mbarrier between loads.

**The `uint32_t phase[NS]` array in the kernel is NOT the mbarrier's
parity.** It's a per-thread *mirror* of what we expect that parity to be
next, used purely as the argument to `mbarrier.try_wait.parity`:

```
hardware side (inside mbar[slot]):  parity = 0 → 1 → 0 → 1 → ...
our software mirror (phase[slot]):  0       → 1 → 0 → 1 → ...
```

The two stay in sync because we flip our mirror right after each wait
returns — at which point the hardware has just flipped its own parity.

If PTX had a `try_wait.next_phase` form that figured this out
automatically, we wouldn't need the mirror at all.

**Why this enables the unified loop:** because each slot has its own
mbarrier with its own auto-resetting parity bit, WAIT on slot S is
*completely independent* of WAIT on slot S'. Drain just means "no new
LOAD after this WAIT" — the slot's mbarrier state machine works the same
way regardless. That's why the TMA kernel folds steady + drain into one
loop gated by `if (next < n_chunks)`, while the cp.async kernel needs
two distinct loops (the global FIFO `wait_group` argument has to
staircase during drain).

### CHUNK_BYTES and NS

The two main knobs:

- **`CHUNK_BYTES`**: bytes per LOAD = bytes per ring-buffer slot. Larger
  chunks give TMA more bandwidth per descriptor but require more SMEM per
  slot.
- **`NS`**: pipeline depth (number of slots). Deeper = more loads in flight =
  more latency hiding, but eats `NS × CHUNK_BYTES` of SMEM per CTA.

We sweep:
- `CHUNK_BYTES ∈ {2K, 4K, 8K, 16K, 32K}`
- `NS ∈ {2, 4, 8}`

Configs where `NS × CHUNK_BYTES > 228 KB` (B200 dynamic SMEM cap) are
skipped (e.g., NS=8 × CHUNK=32K).

### Consume step (shared)

After each LOAD lands in SMEM, the 128 threads read it back and accumulate:

```cpp
float* sm = (float*)(smem + slot * CHUNK_BYTES);
for (int i = 0; i < F32_PER_THREAD; i++) {
    acc += sm[threadIdx.x + i * THREADS];
}
```

Each thread sums every 128th float of the slot into a per-thread register.
Layout is interleaved so a warp's reads always hit 128 contiguous bytes
(bank-conflict-free under SMEM's 32-way bank striping). This step exists
purely as a **DCE defense**: it ensures every loaded byte feeds into `acc`,
which feeds into the final writeback (see §1.5).

### Writeback (DCE defense)

```cpp
out[blockIdx.x * THREADS + threadIdx.x] = acc;
```

Each thread writes its one accumulated `acc` to a unique output slot.

Why? At `-O3`, the compiler chases data dependencies backwards from
observable side effects. Without this store, no user-visible state would
depend on the loaded bytes — the compiler would prove the pipeline has no
effect and elide the entire kernel. The store anchors the dependency chain:

```
store → acc → consume read → SMEM write → cp.async/TMA → HBM read
```

The compiler must preserve every link. Output size is tiny (`NUM_CTAS ×
THREADS × 4 bytes` = 66 KB) so its cost is negligible.

### Working-set sizing — and what it models

Each CTA reads its own disjoint slice of GMEM (no overlap between CTAs). The
total working set per launch is sized to **exceed L2 cache** (~60 MB on B200)
so every iteration actually pulls from HBM rather than hitting L2:

- 1 wave = 132 CTAs (one per SM)
- 2 MB per CTA × 132 CTAs = **264 MB per launch** (≫ L2)

**The per-CTA byte count directly models a matmul row/column strip.** In our
matmul kernels, every CTA streams one `BM × K` strip of A (and one `K × BN`
strip of B) over the lifetime of its K-loop. With our typical autotuned
config — `BM = 128`, `BK = 64`, `K = 4096`, BF16 — the math works out to:

| Quantity              | Formula              | Value     |
|-----------------------|----------------------|-----------|
| CHUNK_BYTES (one tile)| `BM · BK · 2`        | **16 KB** |
| TOTAL_BYTES_PER_CTA   | `BM · K · 2`         | **1 MB**  |
| `n_chunks`            | `K / BK`             | 64        |

So `1 MB per CTA × CHUNK = 16 KB` in this benchmark *is* one matmul
iteration's A-side load profile. The 2 MB variant simulates `K = 8192` (or
`BM = 256, K = 4096`).

We report both. The 2 MB run dilutes prologue/drain overhead more, so its
numbers are closer to steady-state peak; the 1 MB run is the more direct
matmul analogue.

---

## 2. How we compute GB/s

```
gbps = (NUM_CTAS × TOTAL_BYTES_PER_CTA × ITERS) / elapsed_ms / 1e9
     = bytes-actually-read-from-HBM / wall-clock-time
```

Timing is measured with CUDA events bracketing 20 kernel launches, after 5
warmup launches. Concretely (per config):

```python
launch_warmup_5_times()
cuEventRecord(start)
launch_20_times()
cuEventRecord(end)
cuEventSynchronize(end)
ms = cuEventElapsedTime(start, end)
gbps = NUM_CTAS * TOTAL_BYTES_PER_CTA * 20 / (ms / 1000) / 1e9
```

**Note on the formula:** we do not divide by `ITERS`. Instead we *multiply
the numerator* by `ITERS` (total bytes read across all 20 launches) and use
the *total elapsed time* in the denominator. The ratio is exactly the same
as `bytes_per_iter / avg_iter_time` — just rearranged to avoid the
intermediate division. The 5 warmup launches happen *before* `cuEventRecord(start)`,
so they don't count.

**What's in `elapsed_ms`:** *everything* the kernel does — async load issue,
mbarrier waits, the consume reads from SMEM, `__syncthreads`, the writeback.
So this is the *effective* bandwidth seen from the kernel's perspective, not
pure DRAM bandwidth. That's why even the best number (6715 GB/s) sits below
B200's HBM3e theoretical peak (8000 GB/s) — real kernels never get the
entire wall-clock at peak DRAM.

That said, SMEM read bandwidth is far above HBM read bandwidth on B200, so
the load side dominates the wall-clock time. The consume step's cost is
small relative to the HBM read.

---

## 3. Results

B200, 132 CTAs, 20 timed launches, 5 warmup. Bold = winner per (CHUNK, NS).

### 3a. 1 MB per CTA — direct matmul analogue (132 MB / launch)

This is what each CTA loads from A in a typical matmul iteration
(BM=128, BK=64, K=4096, BF16). CHUNK=16K matches our matmul sub-tile size.

| CHUNK | NS=2 TMA / cpa | NS=4 TMA / cpa | NS=8 TMA / cpa |
|-------|----------------|----------------|----------------|
| 2 KB  |  972 / **1977**| 1643 / **3206**| 2175 / **3738**|
| 4 KB  | 1729 / **2806**| 2807 / **3738**| **3738** / 3738|
| 8 KB  | 2695 / **3542**| **4229** / 3739| **5332** / 3737|
| 16 KB | **4190** / 3738| **5595** / 3738| **5620** / 3738|
| 32 KB | **5505** / 3738| **6099** / 3657|     —          |

### 3b. 2 MB per CTA — dilutes prologue/drain overhead (264 MB / launch)

| CHUNK | NS=2 TMA / cpa | NS=4 TMA / cpa | NS=8 TMA / cpa |
|-------|----------------|----------------|----------------|
| 2 KB  |  983 / **2015**| 1685 / **3335**| 2250 / **3966**|
| 4 KB  | 1772 / **2930**| 2965 / **3966**| **3972** / 3966|
| 8 KB  | 2820 / **3747**| **4648** / 3961| **5882** / 3932|
| 16 KB | **4494** / 3966| **6322** / 3961| **6474** / 3915|
| 32 KB | **6122** / 3853| **6715** / 3853|     —          |

### 3c. Throughput vs chunk size at NS=4 (visual)

![Throughput vs chunk size](./load_bench_throughput.png)

Same sweep at finer resolution (4 KB increments) with NS fixed to 4 and
2 MB per CTA:

| CHUNK (KB) |  4  |  8  | 12  | 16  | 20  | 24  | 28  | 32  | 36  | 40  |
|-----------:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|
| TMA bulk   |2959 |4656 |5615 |6367 |6298 |6403 |6619 |6682 |6626 |6608 |
| cp.async.cg|3961 |3966 |3951 |3961 |3950 |3951 |3953 |3853 |3793 |3732 |

The curves cleanly separate two regimes:

- **TMA** rises sharply from 4 KB to ~16 KB (descriptor cost amortizing
  over larger transfers), then plateaus around **6.6 TB/s** — that's
  ~82% of the 8 TB/s HBM3e theoretical peak. Past 16 KB, further chunk
  growth doesn't help because we're already HBM-bandwidth bound.
- **cp.async** is essentially flat at **~3.95 TB/s** from 4 KB through
  28 KB, then *decreases slightly* above 32 KB. The flat region is the
  LSU issue-rate ceiling; the slow decline above 32 KB is most likely
  register pressure from the deeply unrolled per-thread load loop (40 KB
  / 128 / 16 = 20 cp.async instructions per thread per LOAD).
- **Crossover at ~7 KB**, very close to the prior estimate from the
  coarse sweep.

The plot also overlays a **256-threads/CTA** variant for both mechanisms
(dashed lines). The TMA curves overlap exactly with the 128-thread ones —
TMA only ever uses 1 issuer thread, so threads/CTA is irrelevant to its
bandwidth. The cp.async-256 curve also sits right on top of cp.async-128
(sometimes slightly worse at small chunks due to register/launch
overhead). **Doubling the issuer count does NOT raise the cp.async
ceiling**, which means ~3.95 TB/s isn't set by per-CTA LSU issue rate but
by something further down the stack (most likely per-SM HBM/L2 client
bandwidth, since we launch exactly 1 CTA per SM). To push past it you'd
need to co-locate multiple CTAs on each SM — out of scope for this
microbench.

### Discrepancy with SemiAnalysis's Blackwell teardown

The [SemiAnalysis Blackwell tensor-core dissection](https://newsletter.semianalysis.com/p/dissecting-nvidia-blackwell-tensor)
reports cp.async (LDGSTS) peaking at ~6.6 TB/s at 32 KiB in-flight per CTA —
substantially higher than our 3.95 TB/s ceiling. Our 256-threads/CTA test
rules out thread-count as the explanation. The most likely remaining
factors are:

- Multiple CTAs per SM (they may have measured at higher occupancy).
- L2-resident working set (a smaller benchmark would hit L2 hits, not HBM).
- A different "in-flight bytes" axis interpretation.

For our matmul use case the gap is moot — at the ~16 KB tile size of
our actual matmul kernels, even SemiAnalysis's curves show TMA
substantially ahead, matching our directional conclusion.

### 3d. What 1MB → 2MB tells us

Doubling per-CTA work boosts numbers by 6–13%, with the biggest gains on
**large-chunk TMA** configs (TMA-32K-NS=4: 6099 → 6715, +10%). The mechanism
is amortization: prologue + drain are fixed `NS`-load overheads; doubling the
steady-state phase halves their relative cost. cp.async gains less (+6%)
because its ceiling is set by per-thread LSU issue rate, not by prologue
overhead — extending steady state doesn't help when you're issue-bound
throughout.

### Key observations

(Numbers below are from the 1 MB run — the direct matmul analogue.)

1. **cp.async plateaus at ~3.74 TB/s** regardless of chunk size or pipeline
   depth. Once the LSU issue queue is saturated, deeper pipelines or larger
   chunks don't help — you're issue-bound, not bandwidth-bound.

2. **TMA scales nearly linearly with chunk size**: 0.97 → 5.51 TB/s
   (NS=2). The single DMA descriptor sidesteps per-issue overhead; doubling
   the chunk roughly doubles the bandwidth per descriptor.

3. **Crossover at ~8 KB chunks**: below that, cp.async wins (lower issue
   overhead beats TMA's descriptor cost); above, TMA dominates by an
   increasing margin.

4. **Best result: 6099 GB/s** (1 MB / TMA / 32 KB / NS=4), or 6715 GB/s on
   the 2 MB run — ~76–84% of B200's HBM3e theoretical peak.

5. **Deeper pipelines mostly help at small chunks**: at CHUNK=2K, going from
   NS=2 to NS=8 more than doubles TMA bandwidth. At CHUNK=32K, NS=2 vs NS=4
   is only a 10% gain — the chunk is already large enough that
   prologue/drain overhead is a small fraction of total time.

---

## 4. Conclusion

The crossover at ~8 KB chunks explains the ~10% performance gap between our
TMA-based matmul (`b7_msa`/`b8_wb`) and the cp.async variant (`b9_csa`):

- Our matmul tiles are 64 BF16-wide K-subtiles = **128 bytes per row × 128
  rows = 16 KB per A-sub-tile** plus ~16 KB per B-sub-tile.
- At that tile size, TMA delivers ~1.5× the bandwidth of cp.async.
- The matmul is partially compute-bound (tcgen05.mma takes real cycles),
  so the load-side delta gets attenuated — only ~10% reaches the wall.

**Practical takeaways:**

| If you're loading...                | Pick this              |
|-------------------------------------|------------------------|
| Small chunks (< 8 KB) per LOAD      | cp.async.cg            |
| Medium-to-large chunks (≥ 8 KB)     | TMA bulk               |
| Don't know yet                      | TMA — scales better    |

**Why TMA wins at large chunks:** the cost of a `cp.async.bulk` descriptor
is essentially fixed regardless of size, but it transfers `O(chunk)` bytes
per descriptor. cp.async.cg, in contrast, costs `O(chunk / 16)` instructions
per CTA, so its issue-side cost grows linearly with chunk size while its
bandwidth-side cost is similar.

**Why cp.async wins at small chunks:** TMA has fixed per-descriptor latency
(setup, DMA arbitration) that doesn't shrink with the transfer size. For
small transfers, the DMA engine spends most of its time on overhead. 128
threads doing 16-byte loads in parallel can saturate L2/HBM with less
per-byte overhead at small sizes.

**For our matmul workload:** sticking with TMA (`b7_msa`/`b8_wb`) is the
right call. The cp.async variant (`b9_csa`) is useful as a reference for
what synchronization complexity TMA buys you (it does drop the per-stage
`tile_ready_mbar` array), but the perf cost is real and unrecoverable at
our tile sizes.
