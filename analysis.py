"""Speed-up, efficiency and Karp-Flatt tables and charts (for Student 5).

Put the timings CSV files from BOTH laptops in the results/ folder, then run:
    python analysis.py
Outputs in results/: summary_table.csv and comparison charts (PNG).
"""
import glob

import matplotlib.pyplot as plt
import pandas as pd

files = [f for f in glob.glob("results/*_timings*.csv")]
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
par_all = df[df.version == "parallel"].copy()
# Main analysis uses the default design (one chunk per process)
par = par_all[par_all.chunks_per_process.astype(str) == "1"].copy()

# Karp-Flatt experimentally determined serial fraction (needs p > 1)
p = par.processes
par["karp_flatt"] = ((1 / par.speedup) - (1 / p)) / (1 - 1 / p)
par.loc[p == 1, "karp_flatt"] = None

summary = par[["device", "input_size", "processes", "chunks_per_process",
               "avg_time_s", "std_s", "speedup", "efficiency", "karp_flatt", "correct"]]
summary.round(4).to_csv("results/summary_table.csv", index=False)
print(summary.round(3).to_string(index=False))
print("\nAll parallel results correct:", bool(par.correct.all()))

full = par.input_size.max()
for metric, label in [("speedup", "Speed-up (T_seq / T_par)"),
                      ("efficiency", "Efficiency (speed-up / p)"),
                      ("avg_time_s", "Execution time (s)")]:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for device, g in par[par.input_size == full].groupby("device"):
        ax.plot(g.processes, g[metric], marker="o", label=device)
    if metric == "speedup":
        procs = sorted(par.processes.unique())
        ax.plot(procs, procs, "k--", label="Ideal (linear)")
    ax.set(xlabel="Number of processes", ylabel=label,
           title=f"{label} - full dataset ({full:,} reviews)")
    ax.set_xticks(sorted(par.processes.unique()))
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(f"results/chart_{metric}_by_device.png", dpi=200)

for device, g in par.groupby("device"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for size, h in g.groupby("input_size"):
        ax.plot(h.processes, h.speedup, marker="o", label=f"{size:,} reviews")
    ax.set(xlabel="Number of processes", ylabel="Speed-up",
           title=f"Speed-up by input size - {device}")
    ax.set_xticks(sorted(g.processes.unique()))
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(f"results/chart_scalability_{device}.png", dpi=200)
# Optional: compare chunk sizes if any --chunks-per-process runs exist
other = par_all[par_all.chunks_per_process.astype(str) != "1"]
if len(other):
    cmp = pd.concat([par, other])[["device", "input_size", "processes",
                                   "chunks_per_process", "avg_time_s", "speedup"]]
    keys = other[["device", "input_size", "processes"]].drop_duplicates()
    cmp = cmp.merge(keys, on=["device", "input_size", "processes"])
    cmp.sort_values(["device", "input_size", "processes", "chunks_per_process"]) \
       .round(4).to_csv("results/chunk_size_comparison.csv", index=False)
    print("\nChunk-size comparison saved in results/chunk_size_comparison.csv")
print("Charts saved in results/")
