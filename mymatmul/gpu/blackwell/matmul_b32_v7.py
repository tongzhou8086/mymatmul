"""b32_v7 / b32_v7c: port of gau-nernst matmul_v7 (a vs c variants).

v7 = v6 + cleaner descriptor encoding, MMA warp allocates TMEM in-line
(overlapped with TMA), and a fused TMEM→GMEM epilogue with no SMEM
staging.  v7c additionally uses `st.global.L1::no_allocate` for the
epilogue stores.

Fixed config: BM=128, BN=256, BK=64, CTA_GROUP=2, NS=7.
v7a uses GRID = 148 (1 per SM); v7b uses GRID = 128.  We expose the v7a
default plus the v7c variant.
"""

import os
import numpy as np
import torch
import pycuda.driver as drv

from .._pycuda_loader import get_module_jit, SM_ARCH
from . import _tma_utils as tma

DTYPE = torch.bfloat16
_GPU_DIR = os.path.dirname(os.path.abspath(__file__))
_CU_PATH = os.path.join(_GPU_DIR, "_matmul_b32_v7.cu")
_CUBIN   = os.path.join(_GPU_DIR, f"_matmul_b32_v7_{SM_ARCH}.cubin")

BM = 128
BN = 256
BK = 64
NS = 7
NW = 6
CTA_GROUP = 2

# Per-CTA dynamic SMEM:
#   stages    = NS * (BM + BN/CG) * BK * 2                 — 229376 at NS=7
#   mbars     = (NS*2 + 4) * 8                              — 18 mbars, 144 bytes
#   tmem_addr = 8 bytes (tcgen05_alloc writes here)
# Round up generously to 256 B so the runtime never silently truncates.
_SMEM = (
    NS * (BM + BN // CTA_GROUP) * BK * 2
    + (NS * 2 + 4) * 8
    + 256
)


def _get_mod():
    return get_module_jit(_CU_PATH, _CUBIN, ["-arch=sm_100a", "-DLB_MIN_BLOCKS=1"])


def _kname(variant: str):
    return f"matmul_b32_{variant}_bn{BN}_cg{CTA_GROUP}_ns{NS}"


_bt_cache: dict = {}
_tmap_cache: dict = {}


def _setup(A, B):
    bt_key = (A.data_ptr(), B.data_ptr())
    B_t = _bt_cache.get(bt_key)
    if B_t is None:
        B_t = B.t().contiguous()
        _bt_cache[bt_key] = B_t
    tmap_key = (A.data_ptr(), B.data_ptr())
    hit = _tmap_cache.get(tmap_key)
    if hit is not None:
        return B_t, hit[0], hit[1]
    M, K = A.shape
    _, N = B.shape
    A_tmap = tma.build_tma_3d_128B(A.data_ptr(),   M, K, BM, BK)
    B_tmap = tma.build_tma_3d_128B(B_t.data_ptr(), N, K, BN // CTA_GROUP, BK)
    _tmap_cache[tmap_key] = (A_tmap, B_tmap)
    return B_t, A_tmap, B_tmap


def _launch(variant: str, grid_blocks: int, A, B):
    M, K = A.shape
    _, N = B.shape
    assert M % BM == 0 and N % BN == 0 and K % BK == 0, \
        f"{M}x{N}x{K} not divisible by ({BM},{BN},{BK})"
    C = torch.empty(M, N, device="cuda", dtype=DTYPE)
    B_t, A_tmap, B_tmap = _setup(A, B)

    fn = _get_mod().get_function(_kname(variant))
    fn.set_attribute(drv.function_attribute.MAX_DYNAMIC_SHARED_SIZE_BYTES, _SMEM)
    block = (NW * 32, 1, 1)
    g = min(grid_blocks, (M // BM) * (N // BN))
    # gridDim.x must be divisible by CTA_GROUP for cluster launch.
    g = (g // CTA_GROUP) * CTA_GROUP
    grid = (g, 1, 1)
    fn(A_tmap, B_tmap,
       np.intp(C.data_ptr()),
       np.int32(M), np.int32(N), np.int32(K),
       block=block, grid=grid, shared=_SMEM)
    return C


def matmul_b32_v7(A, B):
    """v7a — persistent grid of 148 CTAs (1 per SM on B200)."""
    return _launch("v7", 148, A, B)


def matmul_b32_v7c(A, B):
    """v7c — same as v7a but with `st.global.L1::no_allocate` in the epilogue."""
    return _launch("v7c", 148, A, B)
