"""Plot TMA vs cp.async load throughput from _load_pipe_data.json.

Run benchmarks.bench_load_pipe first to collect data on a B200 node, then
this script to render the plot anywhere matplotlib is available.
"""

import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "_load_pipe_data.json")
_OUT  = os.path.join(os.path.dirname(_HERE), "mymatmul", "gpu", "blackwell",
                     "load_bench_throughput.png")

with open(_DATA) as f:
    d = json.load(f)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(d["chunks_kb"], d["tma_128"], "o-",  color="C0",
        label="TMA bulk, 128 threads/CTA", linewidth=2, markersize=8)
ax.plot(d["chunks_kb"], d["tma_256"], "o--", color="C0",
        label="TMA bulk, 256 threads/CTA", linewidth=2, markersize=8, alpha=0.7)
ax.plot(d["chunks_kb"], d["cpa_128"], "s-",  color="C1",
        label="cp.async.cg, 128 threads/CTA", linewidth=2, markersize=8)
ax.plot(d["chunks_kb"], d["cpa_256"], "s--", color="C1",
        label="cp.async.cg, 256 threads/CTA", linewidth=2, markersize=8, alpha=0.7)
ax.axhline(8000, color="gray", linestyle=":", alpha=0.5,
           label="HBM3e theoretical (8 TB/s)")
ax.set_xlabel("CHUNK_BYTES (KB)")
ax.set_ylabel("Effective bandwidth (GB/s)")
ax.set_title(f"B200: TMA bulk vs cp.async.cg — load throughput\n"
             f"NS={d['ns']}, {d['total_mb_per_cta']} MB per CTA × {d['num_ctas']} CTAs")
ax.set_xticks(d["chunks_kb"])
ax.set_ylim(0, 8500)
ax.grid(True, alpha=0.3)
ax.legend(loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(_OUT, dpi=120)
print(f"Saved {_OUT}")
