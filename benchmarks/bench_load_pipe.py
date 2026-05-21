"""Standalone micro-benchmark: TMA bulk vs cp.async load throughput on B200.

Sweeps (CHUNK_BYTES, NS) across both load mechanisms, measures effective
GMEM read bandwidth.  See `_load_pipe_bench.cu` for the tutorial-quality
kernel source.

Run:  python -m benchmarks.bench_load_pipe
"""

import ctypes, os, subprocess
import numpy as np
import torch
from cuda.bindings import driver as cudrvr

_HERE  = os.path.dirname(os.path.abspath(__file__))
_CU    = os.path.join(_HERE, "_load_pipe_bench.cu")
_NVCC  = "/usr/local/cuda/bin/nvcc"
_ARCH  = "sm_100a"
_CUBIN = os.path.join(_HERE, f"_load_pipe_bench_{_ARCH}.cubin")

# Sweep grid (must match instantiations in the .cu file).
CHUNK_BYTES_SET = [2048, 4096, 8192, 16384, 32768]
NS_SET          = [2, 4, 8]

# Each CTA streams TOTAL_BYTES_PER_CTA of GMEM.  Sized so the working set
# (NUM_CTAS × TOTAL_BYTES_PER_CTA) overflows B200's ~60-MB L2 → real HBM.
TOTAL_BYTES_PER_CTA = 2 << 20    # 2 MB
NUM_CTAS            = 132        # 1 wave on B200 (132 SMs)
THREADS             = 128
WARMUP              = 5
ITERS               = 20


def _chk(err, op=""):
    if err != cudrvr.CUresult.CUDA_SUCCESS:
        _, name = cudrvr.cuGetErrorName(err)
        _, desc = cudrvr.cuGetErrorString(err)
        raise RuntimeError(f"CUDA error in {op}: {name.decode()} — {desc.decode()}")


# ── CUDA context ─────────────────────────────────────────────────────────────
torch.cuda.init()
(err,) = cudrvr.cuInit(0); _chk(err, "cuInit")
err, ctx = cudrvr.cuDevicePrimaryCtxRetain(torch.cuda.current_device())
_chk(err, "primaryCtxRetain")
(err,) = cudrvr.cuCtxSetCurrent(ctx); _chk(err, "ctxSetCurrent")


# ── Compile ──────────────────────────────────────────────────────────────────
if not os.path.exists(_CUBIN) or os.path.getmtime(_CU) > os.path.getmtime(_CUBIN):
    print(f"compiling for {_ARCH} ...", end=" ", flush=True)
    r = subprocess.run(
        [_NVCC, f"-gencode=arch=compute_100a,code={_ARCH}",
         "-O3", "--std=c++17", "--cubin", _CU, "-o", _CUBIN],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc failed:\n{r.stderr}")
    print("done")

err, mod = cudrvr.cuModuleLoad(_CUBIN.encode()); _chk(err, "moduleLoad")


# ── Allocate buffers (reused across all configs) ─────────────────────────────
total_floats = NUM_CTAS * (TOTAL_BYTES_PER_CTA // 4)
in_tensor    = torch.randn(total_floats, device="cuda", dtype=torch.float32)
out_tensor   = torch.empty(NUM_CTAS * THREADS, device="cuda", dtype=torch.float32)


def run_one(kname, chunk_bytes, ns):
    err, fn = cudrvr.cuModuleGetFunction(mod, kname.encode()); _chk(err, f"getFn({kname})")
    smem_bytes = ns * chunk_bytes
    # B200 default static SMEM cap is 48 KB; raise it for larger NS*CHUNK_BYTES.
    if smem_bytes > 48 * 1024:
        (err,) = cudrvr.cuFuncSetAttribute(
            fn,
            cudrvr.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            smem_bytes)
        _chk(err, "setAttribute")

    n_chunks = TOTAL_BYTES_PER_CTA // chunk_bytes
    in_ptr  = ctypes.c_void_p(in_tensor.data_ptr())
    out_ptr = ctypes.c_void_p(out_tensor.data_ptr())
    n       = ctypes.c_int32(n_chunks)
    args    = (ctypes.c_void_p * 3)(
        ctypes.cast(ctypes.pointer(in_ptr),  ctypes.c_void_p),
        ctypes.cast(ctypes.pointer(out_ptr), ctypes.c_void_p),
        ctypes.cast(ctypes.pointer(n),       ctypes.c_void_p),
    )

    # Warmup + timed runs via CUDA events.
    err, evt_a = cudrvr.cuEventCreate(0); _chk(err)
    err, evt_b = cudrvr.cuEventCreate(0); _chk(err)

    def launch():
        (err,) = cudrvr.cuLaunchKernel(
            fn,
            NUM_CTAS, 1, 1,    # grid
            THREADS, 1, 1,     # block
            smem_bytes,
            0,                 # default stream
            args, 0)
        _chk(err, "launch")

    for _ in range(WARMUP): launch()
    (err,) = cudrvr.cuEventRecord(evt_a, 0); _chk(err)
    for _ in range(ITERS): launch()
    (err,) = cudrvr.cuEventRecord(evt_b, 0); _chk(err)
    (err,) = cudrvr.cuEventSynchronize(evt_b); _chk(err)
    err, ms = cudrvr.cuEventElapsedTime(evt_a, evt_b); _chk(err)
    cudrvr.cuEventDestroy(evt_a); cudrvr.cuEventDestroy(evt_b)

    bytes_per_iter = NUM_CTAS * TOTAL_BYTES_PER_CTA
    gbps = bytes_per_iter * ITERS / (ms / 1e3) / 1e9
    return gbps


# ── Sweep ────────────────────────────────────────────────────────────────────
print(f"\nTMA bulk vs cp.async — load throughput (GB/s)")
print(f"  total = {NUM_CTAS} CTAs × {TOTAL_BYTES_PER_CTA >> 20} MB = "
      f"{NUM_CTAS * TOTAL_BYTES_PER_CTA >> 20} MB per iter\n")

header = f"{'CHUNK':>8} | " + " | ".join([f"NS={ns} TMA  cpa" for ns in NS_SET])
print(header)
print("-" * len(header))

_MAX_SMEM = 228 * 1024   # B200 dynamic SMEM cap

for cb in CHUNK_BYTES_SET:
    row = [f"{cb:>8}"]
    for ns in NS_SET:
        if ns * cb > _MAX_SMEM:
            row.append(f"  --   --")
            continue
        tma_gbps = run_one(f"load_tma_cb{cb}_ns{ns}", cb, ns)
        cpa_gbps = run_one(f"load_cpa_cb{cb}_ns{ns}", cb, ns)
        row.append(f"{tma_gbps:6.0f} {cpa_gbps:5.0f}")
    print(" | ".join(row))

print(f"\nB200 HBM3e peak: ~8000 GB/s (theoretical), ~6000–7000 GB/s sustained")
