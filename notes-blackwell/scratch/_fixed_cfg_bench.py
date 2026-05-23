"""Fixed-config bench: b20_bkn vs b25_ep vs b26_w32 at BN=256, BK=64, NS=4.
Compares b25 (x8 batched) vs b26 (single x32 load) — same per-iter data
volume and register pressure, different instruction count.
"""
import torch, triton.testing
from mymatmul.gpu.blackwell.matmul_b20_bkn import (
    _launch as l20, _get_mod as m20, _kname as k20, _smem as s20,
)
from mymatmul.gpu.blackwell.matmul_b25_ep import (
    _launch as l25, _get_mod as m25, _kname as k25, _smem as s25,
)
from mymatmul.gpu.blackwell.matmul_b26_w32 import (
    _launch as l26, _get_mod as m26, _kname as k26, _smem as s26,
)

torch.manual_seed(0)
mod20 = m20()
mod25 = m25()
mod26 = m26()
BN, BK, NS = 256, 64, 4
LDBS = [1, 2, 4, 8, 16, 32]

SIZES = [2048, 3072, 4096, 5120, 6144, 7168, 8192]

print(f"=== Fixed-config bench (BN={BN}, BK={BK}, NS={NS}) ===")
print(f"{'Size':>5} | {'b20 baseline':>14} | " + " | ".join(f"b25 LDB={l:<2}" for l in LDBS) + " | b26 x32")
print("-" * (8 + 16 + 14 * len(LDBS) + 14))

for sz in SIZES:
    A = torch.randn(sz, sz, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(sz, sz, device="cuda", dtype=torch.bfloat16)
    flops = 2 * sz**3

    # Verify all variants produce same output
    ref = A @ B
    Cb = l20(mod20, k20(BN, BK, NS), A, B, BN, BK, s20(BN, BK, NS))
    torch.cuda.synchronize()
    d20 = (Cb.float() - ref.float()).abs().max().item()
    for ldb in LDBS:
        Ck = l25(mod25, k25(BN, BK, NS, ldb), A, B, BN, BK, s25(BN, BK, NS))
        torch.cuda.synchronize()
        d = (Ck.float() - ref.float()).abs().max().item()
        if d > 1.0:
            print(f"!! LDB={ldb} bad diff {d}")
            raise SystemExit(1)

    # Warm everything well to settle thermals
    f20 = lambda: l20(mod20, k20(BN, BK, NS), A, B, BN, BK, s20(BN, BK, NS))
    for _ in range(50): f20()
    torch.cuda.synchronize()

    # Use a long warmup + rep so we measure sustained, but short enough that
    # we don't accumulate session drift mid-experiment
    ms20, _, _ = triton.testing.do_bench(f20, warmup=300, rep=1500, quantiles=(0.5, 0.0, 1.0))
    t20 = flops / ms20 / 1e9

    row = [f"{sz:>5}", f"{t20:>8.1f} TF   "]
    for ldb in LDBS:
        f25 = lambda ldb=ldb: l25(mod25, k25(BN, BK, NS, ldb), A, B, BN, BK, s25(BN, BK, NS))
        ms25, _, _ = triton.testing.do_bench(f25, warmup=300, rep=1500, quantiles=(0.5, 0.0, 1.0))
        t25 = flops / ms25 / 1e9
        delta = (t25 / t20 - 1) * 100
        row.append(f"{t25:>6.1f} ({delta:+.1f}%)")
    # b26 x32
    f26 = lambda: l26(mod26, k26(BN, BK, NS), A, B, BN, BK, s26(BN, BK, NS))
    ms26, _, _ = triton.testing.do_bench(f26, warmup=300, rep=1500, quantiles=(0.5, 0.0, 1.0))
    t26 = flops / ms26 / 1e9
    row.append(f"{t26:>6.1f} ({(t26/t20-1)*100:+.1f}%)")
    print(" | ".join(row))
