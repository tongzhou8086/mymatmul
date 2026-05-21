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

### Working-set sizing

Each CTA reads its own disjoint slice of GMEM (no overlap between CTAs). The
total working set per launch is sized to **exceed L2 cache** (~60 MB on B200)
so every iteration actually pulls from HBM rather than hitting L2:

- 1 wave = 132 CTAs (one per SM)
- Final design: 2 MB per CTA × 132 CTAs = **264 MB per launch** (≫ L2)

We measured both 1 MB and 2 MB per CTA; the 2 MB version dilutes
prologue/drain overhead and is the final reported number.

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

**Important:** `elapsed_ms` covers *everything* the kernel does — async load
issue, mbarrier waits, the consume reads from SMEM, `__syncthreads`, the
writeback. So this is the *effective* bandwidth seen from the kernel's
perspective, not pure DRAM bandwidth. That's why even the best number
(6715 GB/s) sits below B200's HBM3e theoretical peak (8000 GB/s) — real
kernels never get the entire wall-clock at peak DRAM.

That said, SMEM read bandwidth is far above HBM read bandwidth on B200, so
the load side dominates the wall-clock time. The consume step's cost is
small relative to the HBM read.

---

## 3. Results

**Setup:** B200, 132 CTAs, 2 MB per CTA, 264 MB per launch, 20 iters.

### Effective bandwidth (GB/s)

| CHUNK | NS=2 TMA / cpa | NS=4 TMA / cpa | NS=8 TMA / cpa |
|-------|----------------|----------------|----------------|
| 2 KB  |  983 / **2015**| 1685 / **3335**| 2250 / **3966**|
| 4 KB  | 1772 / **2930**| 2965 / **3966**| **3972** / 3966|
| 8 KB  | 2820 / **3747**| **4648** / 3961| **5882** / 3932|
| 16 KB | **4494** / 3966| **6322** / 3961| **6474** / 3915|
| 32 KB | **6122** / 3853| **6715** / 3853|     —          |

Bold = winner for that (CHUNK, NS) cell.

### Key observations

1. **cp.async plateaus at ~3.95 TB/s** regardless of chunk size or pipeline
   depth. Once the LSU issue queue is saturated, deeper pipelines or larger
   chunks don't help — you're issue-bound, not bandwidth-bound.

2. **TMA scales nearly linearly with chunk size**: 0.98 → 6.12 TB/s
   (NS=2). The single DMA descriptor sidesteps per-issue overhead; doubling
   the chunk roughly doubles the bandwidth per descriptor.

3. **Crossover at ~8 KB chunks**: below that, cp.async wins (lower issue
   overhead beats TMA's descriptor cost); above, TMA dominates by an
   increasing margin.

4. **Best result: 6715 GB/s** (TMA / 32 KB / NS=4) — ~84% of B200's HBM3e
   theoretical peak.

5. **Deeper pipelines mostly help at small chunks**: at CHUNK=2K, going from
   NS=2 to NS=8 doubles TMA bandwidth. At CHUNK=32K, NS=2 vs NS=4 is only
   a 10% gain — the chunk is already large enough that prologue/drain
   overhead is a small fraction of total time.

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
