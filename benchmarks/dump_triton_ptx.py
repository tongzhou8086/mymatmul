"""Run triton_bf16_blackwell_kn at a target shape, let it autotune, then
dump the compiled PTX + metadata of the best config into the repo.

Outputs (default for 8192^3):
  mymatmul/gpu/blackwell/_triton_bw_kn_8192.ptx
  mymatmul/gpu/blackwell/_triton_bw_kn_8192.json
"""

import argparse
import json
import os
import sys
import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mymatmul.gpu.matmul_triton import (
    _matmul_bf16_bw_kn_kernel,
    triton_bf16_blackwell_kn,
)


def _ptx_outpath(shape: int) -> str:
    base = os.path.join(os.path.dirname(__file__), "..",
                        "mymatmul", "gpu", "blackwell")
    return os.path.abspath(os.path.join(base, f"_triton_bw_kn_{shape}"))


def dump(shape: int):
    M = N = K = shape
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)

    # First call triggers autotune + JIT compile of the chosen config.
    print(f"[dump] warmup + autotune at {M}x{N}x{K} ...")
    _ = triton_bf16_blackwell_kn(A, B)
    torch.cuda.synchronize()

    # The autotuned JIT function's `.cache` (a dict keyed by device → dict
    # keyed by signature → CompiledKernel) holds the compiled artifacts.
    # `_matmul_bf16_bw_kn_kernel` is a triton.runtime.Autotuner wrapping a
    # JITFunction; unwrap.
    autotuner = _matmul_bf16_bw_kn_kernel
    jit_fn = autotuner.fn
    print(f"[dump] best config: {autotuner.best_config}")

    # Cache layout differs across Triton versions; flatten everything we
    # can find that looks like a CompiledKernel (has `.asm`).
    candidates = []
    def collect(obj, depth=0):
        if depth > 4:
            return
        if hasattr(obj, "asm") and isinstance(getattr(obj, "asm"), dict):
            candidates.append(obj)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                collect(v, depth + 1)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                collect(v, depth + 1)
    collect(jit_fn.device_caches if hasattr(jit_fn, "device_caches") else None)
    collect(getattr(jit_fn, "cache", None))

    if not candidates:
        raise RuntimeError("No CompiledKernel with .asm found in JITFunction cache.")
    # If multiple, pick the largest PTX (the autotuned config likely yields
    # the most code).  Failing that, just the first.
    candidates.sort(key=lambda k: len(k.asm.get("ptx", "")), reverse=True)
    ck = candidates[0]
    ptx = ck.asm["ptx"]

    # Pull whatever launch metadata we can extract.
    meta = {
        "shape": [M, N, K],
        "best_config": str(autotuner.best_config),
        "best_config_kwargs": dict(autotuner.best_config.kwargs),
        "num_warps": autotuner.best_config.num_warps,
        "num_stages": autotuner.best_config.num_stages,
        "num_ctas": getattr(autotuner.best_config, "num_ctas", 1),
        "metadata": {k: (v if isinstance(v, (int, float, str, bool, list, dict)) else repr(v))
                     for k, v in (ck.metadata._asdict().items()
                                  if hasattr(ck.metadata, "_asdict")
                                  else vars(ck.metadata).items())},
        "name": getattr(ck, "name", None) or getattr(ck.metadata, "name", None),
        "shared": getattr(ck.metadata, "shared", None),
        "n_regs": getattr(ck.metadata, "n_regs", None),
        "n_spills": getattr(ck.metadata, "n_spills", None),
        "cluster_dims": getattr(ck.metadata, "cluster_dims", None),
        "triton_version": triton.__version__,
    }

    out_base = _ptx_outpath(shape)
    with open(out_base + ".ptx", "w") as f:
        f.write(ptx)
    with open(out_base + ".json", "w") as f:
        json.dump(meta, f, indent=2, default=repr)
    # Cubin is the truly-loadable artifact (driver-side ptxas may not
    # understand the PTX version Triton emits; cubin is already SASS).
    cubin = ck.asm.get("cubin")
    if cubin is not None:
        if isinstance(cubin, str):
            cubin = cubin.encode("latin-1")
        with open(out_base + ".cubin", "wb") as f:
            f.write(cubin)
        print(f"[dump] wrote {out_base}.cubin ({len(cubin)} bytes)")
    print(f"[dump] wrote {out_base}.ptx ({len(ptx)} bytes)")
    print(f"[dump] wrote {out_base}.json")
    print(f"[dump] kernel name: {meta['name']}  shared={meta['shared']}  "
          f"n_regs={meta['n_regs']}  n_spills={meta['n_spills']}")
    return ck, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", type=int, default=8192)
    args = ap.parse_args()
    dump(args.shape)


if __name__ == "__main__":
    main()
