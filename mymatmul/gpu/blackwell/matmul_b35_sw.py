"""b35_sw: b34_cl2_kn + Triton-style chunked CTA swizzle for L2 reuse.

Same kernel as b34_cl2_kn except for the bid → (bid_m, bid_n) mapping:
clusters walk GROUP_SIZE_M cluster-rows in M, then iterate N, then
advance to the next M-chunk.  Swizzle is applied at the cluster-tile
granularity so the cluster pairing stays intact.

Expected to help at large grids (7168+) where the previous N-major
walk lost L2 reuse on A.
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
_CU_PATH = os.path.join(_GPU_DIR, "_matmul_b35_sw.cu")
_CUBIN   = os.path.join(_GPU_DIR, f"_matmul_b35_sw_{SM_ARCH}.cubin")

BM = 128
NW = 4
CTA_GROUP = 2
_CONFIGS = [
    (256,  64, 7),
    (256,  64, 6),
    (256,  64, 5),
    (256,  64, 4),
    (256, 128, 3),
]

_MAX_SMEM = 228 * 1024


def _smem(bn, bk, ns):
    # Per-CTA SMEM: NS * (BM + BN/CTA_GROUP) * BK * 2
    return ns * (BM + bn // CTA_GROUP) * bk * 2


def _legal(bn, bk, ns):
    return _smem(bn, bk, ns) <= _MAX_SMEM


def _get_mod():
    return get_module_jit(_CU_PATH, _CUBIN, ["-arch=sm_100a", "-DLB_MIN_BLOCKS=1"])


def _kname(bn, bk, ns):
    return f"matmul_b35_sw_bm{BM}_bn{bn}_bk{bk}_ns{ns}"


_tmap_cache: dict = {}    # (A_ptr, B_ptr, bn, bk) → (A_tmap, B_tmap)


def _setup(A, B, bn, bk):
    """No B transpose — K-major B is consumed directly.  Only the TMA
    descriptors are cached per (A, B, bn, bk) so do_bench reps see
    kernel-only time."""
    tmap_key = (A.data_ptr(), B.data_ptr(), bn, bk)
    hit = _tmap_cache.get(tmap_key)
    if hit is not None:
        return hit
    M, K = A.shape
    _, N = B.shape
    # A: (M, K) row-major; B: (K, N) row-major.  B's TMA box is
    # (bk, 64) — each load fetches one 64-wide N-slab of the full K
    # range.  The kernel issues (BN/CTA_GROUP)/64 such bulks per CTA
    # per stage.
    A_tmap = tma.build_tma_2d(A.data_ptr(), M, K, BM, 64, tma.SWIZZLE_128B)
    B_tmap = tma.build_tma_2d(B.data_ptr(), K, N, bk, 64, tma.SWIZZLE_128B)
    _tmap_cache[tmap_key] = (A_tmap, B_tmap)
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
    grid_x = (M // BM) * (N // bn)
    assert grid_x % CTA_GROUP == 0
    grid = (grid_x, 1, 1)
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
    if K // bk < ns:
        return False
    if (M // BM) * (N // bn) % CTA_GROUP != 0:
        return False
    if (M // BM) % 2 != 0:
        return False
    return _legal(bn, bk, ns)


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


def matmul_b35_sw(A, B):
    M, K = A.shape
    _, N = B.shape
    key = (M, N, K)
    if key not in _best:
        cfgs = [c for c in _CONFIGS if _legal_for_problem(c, M, N, K)]
        print(f"[b35_sw] autotuning {M}x{N}x{K} over {len(cfgs)} configs ...")
        _best[key] = _tune(M, N, K)
        bn, bk, ns = _best[key]
        print(f"[b35_sw] best: BN={bn} BK={bk} NS={ns}")
    bn, bk, ns = _best[key]
    return _launch(_get_mod(), _kname(bn, bk, ns), A, B, bn, bk, _smem(bn, bk, ns))
