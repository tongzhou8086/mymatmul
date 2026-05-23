"""b25_ep: b20_bkn + software-pipelined TMEM drain (LD_BATCH tunable).

Issues LD_BATCH tcgen05.ld back-to-back per epilogue iteration, then a
single tcgen05.wait::ld — letting the TMEM port have multiple loads in
flight.  LD_BATCH=1 is identical to b20_bkn.

Autotunes over (BN, BK, NS, LD_BATCH).
LD_BATCH ∈ {1, 2, 4, 8, 16, 32}; constrained by 8*LDB | BN.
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
_CU_PATH = os.path.join(_GPU_DIR, "_matmul_b25_ep.cu")
_CUBIN   = os.path.join(_GPU_DIR, f"_matmul_b25_ep_{SM_ARCH}.cubin")

BM = 128
NW = 4
_BNS = [64, 128, 256]
_BKS = [64, 128]
_NSS = [2, 3, 4, 5]
_LDBS = [1, 2, 4, 8, 16, 32]

_MAX_SMEM = 200 * 1024


def _smem(bn, bk, ns):
    return ns * (BM + bn) * bk * 2


def _legal(bn, bk, ns, ldb):
    # LD_BATCH * 8 must divide BN (each lane handles BN/8 chunks, batched LDB at a time)
    if bn % (8 * ldb) != 0: return False
    return _smem(bn, bk, ns) <= _MAX_SMEM


_CONFIGS = [(bn, bk, ns, ldb)
            for bn in _BNS for bk in _BKS for ns in _NSS for ldb in _LDBS
            if _legal(bn, bk, ns, ldb)]


def _get_mod():
    return get_module_jit(_CU_PATH, _CUBIN, ["-arch=sm_100a", "-DLB_MIN_BLOCKS=1"])


def _kname(bn, bk, ns, ldb):
    return f"matmul_b25_ep_bm{BM}_bn{bn}_bk{bk}_ns{ns}_ldb{ldb}"


_setup_cache: dict = {}


def _setup(A, B, bn, bk):
    key = (A.data_ptr(), A.shape, B.data_ptr(), B.shape, bn, bk)
    hit = _setup_cache.get(key)
    if hit is not None:
        return hit
    M, K = A.shape
    _, N = B.shape
    A_tmap = tma.build_tma_2d(A.data_ptr(), M, K, BM, 64, tma.SWIZZLE_128B)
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
    grid = ((M // BM) * (N // bn), 1, 1)
    fn(A_tmap, B_tmap,
       np.intp(C.data_ptr()),
       np.int32(M), np.int32(N), np.int32(K),
       block=block, grid=grid, shared=smem_bytes)
    return C


_best: dict = {}


def _legal_for_problem(cfg, M, N, K):
    bn, bk, ns, ldb = cfg
    if M % BM != 0 or N % bn != 0 or K % bk != 0:
        return False
    if K // bk < ns:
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
        bn, bk, ns, ldb = cfg
        kn = _kname(bn, bk, ns, ldb)
        sb = _smem(bn, bk, ns)
        try:
            ms_med, _, _ = triton.testing.do_bench(
                lambda bn=bn, bk=bk, ns=ns, ldb=ldb, kn=kn, sb=sb:
                    _launch(mod, kn, A, B, bn, bk, sb),
                warmup=10, rep=50, quantiles=(0.5, 0.0, 1.0))
        except Exception as e:
            print(f"  [{idx+1}/{n}] BN={bn} BK={bk} NS={ns} LDB={ldb}  FAILED: {e}")
            continue
        tflops = 2 * M * N * K / (ms_med / 1e3) / 1e12
        print(f"  [{idx+1:3d}/{n}] BN={bn:3d} BK={bk:3d} NS={ns} LDB={ldb:3d}  {tflops:6.1f} TFLOPS")
        if ms_med < best_t:
            best_t = ms_med
            best_cfg = cfg
    return best_cfg


def matmul_b25_ep(A, B):
    M, K = A.shape
    _, N = B.shape
    key = (M, N, K)
    if key not in _best:
        cfgs = [c for c in _CONFIGS if _legal_for_problem(c, M, N, K)]
        print(f"[b25_ep] autotuning {M}x{N}x{K} over {len(cfgs)} configs ...")
        _best[key] = _tune(M, N, K)
        bn, bk, ns, ldb = _best[key]
        print(f"[b25_ep] best: BN={bn} BK={bk} NS={ns} LDB={ldb}")
    bn, bk, ns, ldb = _best[key]
    return _launch(_get_mod(), _kname(bn, bk, ns, ldb), A, B, bn, bk, _smem(bn, bk, ns))
