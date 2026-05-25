"""Replay Triton's compiled PTX directly via pycuda — no Triton at runtime.

The dump script (`benchmarks/dump_triton_ptx.py`) saves the PTX + launch
metadata of the autotune-selected best config for a given shape.  This
wrapper loads that PTX through `cuModuleLoadData` and launches the kernel
with the exact ABI Triton's launcher uses:

    params: A_ptr, B_ptr, C_ptr, M, N, K, global_scratch_ptr, profile_scratch_ptr
    block:  metadata.num_warps * 32   (from .reqntid in the PTX)
    grid:   (NUM_SMS, 1, 1)            (persistent — kernel internally loops)
    shared: metadata.shared            (~448 KiB at the 8192³ best config)

Currently hard-coded to the 8192³ dump.  This file exists so we have a
known-good baseline to read line-by-line as we decompile Triton's PTX into
hand-written CUDA.
"""

import json
import os

import numpy as np
import torch
import pycuda.driver as drv

# Ensure CUDA context is current (pycuda autoinit-equivalent via project loader).
from .._pycuda_loader import SM_ARCH, _ensure_ctx  # noqa: F401


DTYPE = torch.bfloat16
_GPU_DIR = os.path.dirname(os.path.abspath(__file__))


def _artifact_paths(shape: int):
    base = os.path.join(_GPU_DIR, f"_triton_bw_kn_{shape}")
    return base + ".ptx", base + ".json"


_mod_cache: dict = {}


def _load(shape: int):
    """Load the PTX module and return (function, metadata)."""
    if shape in _mod_cache:
        return _mod_cache[shape]
    _ensure_ctx()
    ptx_path, meta_path = _artifact_paths(shape)
    cubin_path = ptx_path[:-4] + ".cubin"
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"missing {meta_path}; run `python benchmarks/dump_triton_ptx.py "
            f"--shape {shape}` first.")
    with open(meta_path) as f:
        meta = json.load(f)

    # Prefer the PTX path so we're genuinely "loading Triton's PTX".  The
    # driver-side ptxas on CUDA-13 boxes only knows PTX 9.0, while Triton's
    # LLVM backend tags everything as 9.1 by default — patch the version
    # directive and try.  If that fails, fall back to the cubin.
    mod = None
    if os.path.exists(ptx_path):
        with open(ptx_path) as f:
            ptx = f.read()
        # Downgrade the version directive if needed.  9.0 supports all
        # sm_100a instructions Triton emits for this kernel; the 9.1 tag
        # is just LLVM's default for CUDA-13 builds.
        ptx_fixed = ptx.replace(".version 9.1", ".version 9.0", 1)
        try:
            mod = drv.module_from_buffer(ptx_fixed.encode("utf-8"))
        except drv.Error as e:
            print(f"[triton_ptx_replay] PTX load failed ({e}); falling back to cubin.")
            mod = None
    if mod is None:
        if not os.path.exists(cubin_path):
            raise FileNotFoundError(
                f"both PTX load and cubin missing: {ptx_path}, {cubin_path}")
        with open(cubin_path, "rb") as f:
            blob = f.read()
        mod = drv.module_from_buffer(blob)
    name = meta["name"]
    fn = mod.get_function(name)

    shared = int(meta["shared"])
    if shared > 0:
        fn.set_attribute(
            drv.function_attribute.MAX_DYNAMIC_SHARED_SIZE_BYTES, shared)

    _mod_cache[shape] = (fn, meta, mod)  # keep mod alive
    return _mod_cache[shape]


# Pre-allocated scratch buffers (per-process, reused across launches).
_scratch_cache: dict = {}


def _scratch(nbytes: int, align: int) -> torch.Tensor:
    key = (nbytes, align)
    buf = _scratch_cache.get(key)
    if buf is not None:
        return buf
    # Over-allocate so we can align the pointer manually if needed.  Triton's
    # global_scratch is allocated with the requested alignment by its
    # allocator; here we just rely on torch.empty(int8) being byte-addressable
    # and align with a small padding.
    n = max(nbytes, 1) + align
    buf = torch.empty(n, device="cuda", dtype=torch.int8)
    _scratch_cache[key] = buf
    return buf


def _aligned_ptr(t: torch.Tensor, align: int) -> int:
    p = t.data_ptr()
    rem = p % align
    if rem == 0:
        return p
    return p + (align - rem)


_NUM_SMS = None


def _num_sms() -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
    return _NUM_SMS


def matmul_triton_ptx_replay(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Run the cached Triton-compiled BF16 kernel via raw PTX launch.

    A: (M, K) BF16 row-major.  B: (K, N) BF16 row-major.  Returns C (M, N) BF16.
    Hard-coded to the 8192³ PTX dump — falls back if M=N=K≠8192 still legal
    for the kernel (BM=128, BN=256, BK=64 divisibility).
    """
    assert A.dtype == DTYPE and B.dtype == DTYPE
    M, K = A.shape
    K_, N = B.shape
    assert K == K_

    fn, meta, _mod = _load(8192)
    # Sanity: the cached kernel's tile shape must divide the call shape.
    bm = meta["best_config_kwargs"]["BLOCK_SIZE_M"]
    bn = meta["best_config_kwargs"]["BLOCK_SIZE_N"]
    bk = meta["best_config_kwargs"]["BLOCK_SIZE_K"]
    if M % bm or N % bn or K % bk:
        raise ValueError(
            f"shape {M}x{N}x{K} not divisible by cached tile ({bm},{bn},{bk}); "
            f"dump a PTX for this shape or pick a divisible one.")

    C = torch.empty((M, N), device="cuda", dtype=DTYPE)

    # Two scratch buffers — `global_scratch` (384 B at align 128) is required
    # by the Triton runtime even when the kernel itself never reads it for a
    # plain GEMM; `profile_scratch` is 0 B so we pass a null-ish 1-byte stub.
    md = meta["metadata"]
    gs_size  = int(md.get("global_scratch_size", 0))
    gs_align = int(md.get("global_scratch_align", 1))
    ps_size  = int(md.get("profile_scratch_size", 0))
    ps_align = int(md.get("profile_scratch_align", 1))

    gs_buf = _scratch(gs_size, gs_align) if gs_size else _scratch(1, 1)
    ps_buf = _scratch(ps_size, ps_align) if ps_size else _scratch(1, 1)
    gs_ptr = _aligned_ptr(gs_buf, gs_align) if gs_size else 0
    ps_ptr = _aligned_ptr(ps_buf, ps_align) if ps_size else 0

    # .reqntid 128 in the PTX → 4 warps × 32 threads per block.
    num_warps = int(md["num_warps"])
    block = (num_warps * 32, 1, 1)
    grid = (_num_sms(), 1, 1)
    shared = int(meta["shared"])

    fn(np.intp(A.data_ptr()),
       np.intp(B.data_ptr()),
       np.intp(C.data_ptr()),
       np.int32(M), np.int32(N), np.int32(K),
       np.intp(gs_ptr),
       np.intp(ps_ptr),
       block=block, grid=grid, shared=shared)
    return C
