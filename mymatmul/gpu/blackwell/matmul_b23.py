"""b23: b22_p + dedicated C-staging SMEM (subtiled along N).

Adds a dedicated C_sh region (sized for BM × BN/2 to fit B200's ~228 KB
SMEM budget at NS=4, BN=256).  Epilogue drain + writeback wraps in a
2-iter loop over N halves.

Standalone perf vs b22_p: roughly neutral (the +1 __syncthreads from
subtiling balances against the dropped end-of-body sync).  Purpose is
structural prep: C_sh no longer aliased onto A/B SMEM means a future
variant can have tile k's writeback run in parallel with tile k+1's
TMA-load into the same physical SMEM region.

Autotunes over (BN, BK, NS) for fixed BM=128.
"""

import os
import numpy as np
import torch
import triton.testing
import pycuda.driver as drv

from .._pycuda_loader import get_module_jit, SM_ARCH
from . import _tma_utils as tma

DTYPE = torch.bfloat16
_GPU_DIR = os.path.dirname(os.path.abspath(__file__))
_CU_PATH = os.path.join(_GPU_DIR, "_matmul_b23.cu")
_CUBIN   = os.path.join(_GPU_DIR, f"_matmul_b23_{SM_ARCH}.cubin")

BM = 128
NW = 4
_BNS = [64, 128, 256]
_BKS = [64, 128]
_NSS = [2, 3, 4, 5]

_MAX_SMEM = 228 * 1024   # B200 dynamic-SMEM cap (Triton's allocation = 224 KB)


def _smem(bn, bk, ns):
    # A + B ring buffer + dedicated C_sh (subtiled to BN/2, with 8-bf16 pad)
    return ns * (BM + bn) * bk * 2 + BM * (bn // 2 + 8) * 2


def _legal(bn, bk, ns):
    return _smem(bn, bk, ns) <= _MAX_SMEM


_CONFIGS = [(bn, bk, ns) for bn in _BNS for bk in _BKS for ns in _NSS if _legal(bn, bk, ns)]


def _get_mod():
    return get_module_jit(_CU_PATH, _CUBIN, ["-arch=sm_100a", "-DLB_MIN_BLOCKS=1"])


def _kname(bn, bk, ns):
    return f"matmul_b23_bm{BM}_bn{bn}_bk{bk}_ns{ns}"


_setup_cache: dict = {}


def _setup(A, B, bn, bk):
    """Cache TMA descriptors per (A, B, bn, bk).  NO B-transpose — B is
    passed directly in (K, N) row-major form.

    Bench reuses the same A, B tensors across do_bench reps; caching
    avoids rebuilding the (cheap) TMA descriptors each call."""
    key = (A.data_ptr(), A.shape, B.data_ptr(), B.shape, bn, bk)
    hit = _setup_cache.get(key)
    if hit is not None:
        return hit
    M, K = A.shape
    _, N = B.shape
    A_tmap = tma.build_tma_2d(A.data_ptr(), M, K, BM, 64, tma.SWIZZLE_128B)
    # B is (K, N) row-major; load (BK, 64) tiles directly from this layout.
    B_tmap = tma.build_tma_2d(B.data_ptr(), K, N, bk, 64, tma.SWIZZLE_128B)
    _setup_cache[key] = (A_tmap, B_tmap)
    return A_tmap, B_tmap


def _launch(mod, kname, A, B, bn, bk, smem_bytes):
    M, K = A.shape
    _, N = B.shape
    C = torch.empty(M, N, device="cuda", dtype=DTYPE)
    A_tmap, B_tmap = _setup(A, B, bn, bk)

    fn = mod.get_function(kname)
    if smem_bytes > 0:
        fn.set_attribute(drv.function_attribute.MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes)
    block = (NW * 32, 1, 1)
    num_tiles = (M // BM) * (N // bn)
    num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    grid = (min(num_tiles, num_sms), 1, 1)
    fn(A_tmap, B_tmap,
       np.intp(C.data_ptr()),
       np.int32(M), np.int32(N), np.int32(K),
       block=block, grid=grid, shared=smem_bytes)
    return C


_best: dict = {}


def _legal_for_problem(cfg, M, N, K):
    bn, bk, ns = cfg
    if M % BM != 0 or N % bn != 0 or K % bk != 0:
        return False
    if K // bk < ns:    # need at least NS K-tiles to fill the pipeline
        return False
    return True


def _tune(M, N, K):
    A = torch.randn(M, K, device="cuda", dtype=DTYPE)
    B = torch.randn(K, N, device="cuda", dtype=DTYPE)
    mod = _get_mod()

    cfgs = [c for c in _CONFIGS if _legal_for_problem(c, M, N, K)]
    best_t = float("inf")
    best_cfg = cfgs[0]
    n = len(cfgs)
    for idx, cfg in enumerate(cfgs):
        bn, bk, ns = cfg
        kn = _kname(bn, bk, ns)
        sb = _smem(bn, bk, ns)
        try:
            ms_med, _, _ = triton.testing.do_bench(
                lambda bn=bn, bk=bk, ns=ns, kn=kn, sb=sb:
                    _launch(mod, kn, A, B, bn, bk, sb),
                warmup=10, rep=50, quantiles=(0.5, 0.0, 1.0))
        except Exception as e:
            print(f"  [{idx+1}/{n}] BN={bn} BK={bk} NS={ns}  FAILED: {e}")
            continue
        tflops = 2 * M * N * K / (ms_med / 1e3) / 1e12
        print(f"  [{idx+1:2d}/{n}] BN={bn:3d} BK={bk:3d} NS={ns}  {tflops:6.1f} TFLOPS")
        if ms_med < best_t:
            best_t = ms_med
            best_cfg = cfg
    return best_cfg


def matmul_b23(A, B):
    M, K = A.shape
    _, N = B.shape
    key = (M, N, K)
    if key not in _best:
        cfgs = [c for c in _CONFIGS if _legal_for_problem(c, M, N, K)]
        print(f"[b23] autotuning {M}x{N}x{K} over {len(cfgs)} configs ...")
        _best[key] = _tune(M, N, K)
        bn, bk, ns = _best[key]
        print(f"[b23] best: BN={bn} BK={bk} NS={ns}")
    bn, bk, ns = _best[key]
    return _launch(_get_mod(), _kname(bn, bk, ns), A, B, bn, bk, _smem(bn, bk, ns))
