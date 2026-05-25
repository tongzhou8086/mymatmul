"""b39_swauto: b35_sw with GROUP_SIZE_M templatized for autotune.

Autotunes over (BN, BK, NS) × GSM where GSM ∈ {1, 4, 8, 16} controls
the chunk size of the cluster-level CTA swizzle.  At GSM=8 this is
identical to b35_sw.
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
_CU_PATH = os.path.join(_GPU_DIR, "_matmul_b39_swauto.cu")
_CUBIN   = os.path.join(_GPU_DIR, f"_matmul_b39_swauto_{SM_ARCH}.cubin")

BM = 128
NW = 4
CTA_GROUP = 2

# (BN, BK, NS, GSM) — the .cu emits one launcher per combination.
_BN_BK_NS = [
    (256,  64, 7),
    (256,  64, 6),
    (256,  64, 5),
    (256,  64, 4),
    (256, 128, 3),
]
_GSMS = [1, 4, 8, 16]
_CONFIGS = [(bn, bk, ns, gsm)
            for (bn, bk, ns) in _BN_BK_NS
            for gsm in _GSMS]

_MAX_SMEM = 228 * 1024


def _smem(bn, bk, ns):
    return ns * (BM + bn // CTA_GROUP) * bk * 2


def _legal(bn, bk, ns):
    return _smem(bn, bk, ns) <= _MAX_SMEM


def _get_mod():
    return get_module_jit(_CU_PATH, _CUBIN, ["-arch=sm_100a", "-DLB_MIN_BLOCKS=1"])


def _kname(bn, bk, ns, gsm):
    return f"matmul_b39_swauto_bm{BM}_bn{bn}_bk{bk}_ns{ns}_gsm{gsm}"


_tmap_cache: dict = {}


def _setup(A, B, bn, bk):
    tmap_key = (A.data_ptr(), B.data_ptr(), bn, bk)
    hit = _tmap_cache.get(tmap_key)
    if hit is not None:
        return hit
    M, K = A.shape
    _, N = B.shape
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
    bn, bk, ns, gsm = cfg
    if M % BM != 0 or N % bn != 0 or K % bk != 0:
        return False
    if K // bk < ns:
        return False
    if (M // BM) * (N // bn) % CTA_GROUP != 0:
        return False
    if (M // BM) % 2 != 0:
        return False
    # GSM must not exceed num_cluster_m (= grid_m / CTA_GROUP) — the
    # swizzle's `min(num_cluster_m - first_clust_m, GROUP_SIZE_M)` handles
    # ragged groups, but if GSM > num_cluster_m the first group already
    # falls off the end.  Still works (gsm clamps), but it's just N-major
    # with extra arithmetic — exclude as not-meaningfully-different.
    num_cluster_m = (M // BM) // CTA_GROUP
    if gsm > num_cluster_m:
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
        bn, bk, ns, gsm = cfg
        kn = _kname(bn, bk, ns, gsm)
        sb = _smem(bn, bk, ns)
        try:
            # rep=200 (vs the usual 50) to dampen noise at the few-% level
            # we care about for GSM picks.  The autotune already runs every
            # config 20× per shape — bumping rep makes each measurement more
            # trustworthy.
            ms_med, _, _ = triton.testing.do_bench(
                lambda bn=bn, bk=bk, kn=kn, sb=sb:
                    _launch(mod, kn, A, B, bn, bk, sb),
                warmup=20, rep=200, quantiles=(0.5, 0.0, 1.0))
        except Exception as e:
            print(f"  [{idx+1:2d}/{n}] BN={bn} BK={bk} NS={ns} GSM={gsm:2d}  FAILED: {e}")
            continue
        tflops = 2 * M * N * K / (ms_med / 1e3) / 1e12
        print(f"  [{idx+1:2d}/{n}] BN={bn:3d} BK={bk:3d} NS={ns} GSM={gsm:2d}  {tflops:6.1f} TFLOPS")
        if ms_med < best_t:
            best_t = ms_med
            best_cfg = cfg
    return best_cfg


def matmul_b39_swauto(A, B):
    M, K = A.shape
    _, N = B.shape
    key = (M, N, K)
    if key not in _best:
        cfgs = [c for c in _CONFIGS if _legal_for_problem(c, M, N, K)]
        print(f"[b39_swauto] autotuning {M}x{N}x{K} over {len(cfgs)} configs ...")
        _best[key] = _tune(M, N, K)
        bn, bk, ns, gsm = _best[key]
        print(f"[b39_swauto] best: BN={bn} BK={bk} NS={ns} GSM={gsm}")
    bn, bk, ns, gsm = _best[key]
    return _launch(_get_mod(), _kname(bn, bk, ns, gsm), A, B, bn, bk, _smem(bn, bk, ns))
