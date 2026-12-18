"""Benchmark: sequential vs parallel on different input sizes and process counts.

Students 3 and 4 run this SAME script on their own laptops (two different
CPU architectures). It records the hardware automatically and saves:
    results/<device>_device_info.json
    results/<device>_timings.csv

Run:   python benchmark.py
Quick test (small sizes, 1 repeat):
       python benchmark.py --sizes 10000 50000 --repeats 1
Options:
       --processes 1 2 4 8        process counts to test (default 1 2 4 8)
       --repeats 3                runs per setting, averaged (default 3)
       --chunks-per-process 1     1 = one chunk per process (default)
"""
import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import time

from sequential import sequential_text_analysis
from parallel import parallel_text_analysis
from text_analysis import load_reviews, same_results, INPUT_SIZES


def cpu_name():
    """Return the real CPU model name on Windows, macOS or Linux."""
    try:
        system = platform.system()
        if system == "Windows":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                return out.splitlines()[0].strip()
        elif system == "Darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True).stdout.strip()
            if out:
                return out
        else:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


def device_info():
    info = {
        "cpu": cpu_name(),
        "architecture": platform.machine(),
        "logical_cores": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except ImportError:
        info["physical_cores"] = "unknown (pip install psutil)"
        info["ram_gb"] = "unknown (pip install psutil)"
    return info


def time_runs(function, *args, repeats=3):
    """Run a function several times; return the average, the std dev and the last result."""
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function(*args)
        times.append(time.perf_counter() - start)
    std = statistics.stdev(times) if len(times) > 1 else 0.0
    return statistics.mean(times), std, times, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=None)
    parser.add_argument("--processes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunks-per-process", type=int, default=1)
    args = parser.parse_args()

    info = device_info()
    device = re.sub(r"[^A-Za-z0-9]+", "_", info["cpu"]).strip("_")[:40]
    print("Device:", json.dumps(info, indent=2))

    all_reviews = load_reviews()
    sizes = args.sizes or [s or len(all_reviews) for s in INPUT_SIZES]
    sizes = [min(s, len(all_reviews)) for s in sizes]

    os.makedirs("results", exist_ok=True)
    with open(f"results/{device}_device_info.json", "w") as f:
        json.dump(info, f, indent=2)

    rows = []
    header = ["device", "input_size", "version", "processes", "chunks_per_process",
              "avg_time_s", "std_s", "run_times_s", "speedup", "efficiency", "correct"]

    for size in sizes:
        reviews = all_reviews[:size]
        t_seq, sd_seq, runs, seq = time_runs(sequential_text_analysis, reviews,
                                             repeats=args.repeats)
        print(f"\nSize {size:>7,}: sequential = {t_seq:.4f} s")
        rows.append([device, size, "sequential", 1, "-", round(t_seq, 6), round(sd_seq, 6),
                     ";".join(f"{t:.4f}" for t in runs), 1.0, 1.0, True])

        for p in args.processes:
            t_par, sd_par, runs, par = time_runs(
                parallel_text_analysis, reviews, p, args.chunks_per_process,
                repeats=args.repeats)
            ok = same_results(seq, par)
            speedup = t_seq / t_par
            print(f"   {p} processes = {t_par:.4f} s  speedup = {speedup:.2f}  "
                  f"efficiency = {speedup / p:.2f}  correct = {ok}")
            rows.append([device, size, "parallel", p, args.chunks_per_process,
                         round(t_par, 6), round(sd_par, 6),
                         ";".join(f"{t:.4f}" for t in runs),
                         round(speedup, 4), round(speedup / p, 4), ok])

    suffix = "" if args.chunks_per_process == 1 else f"_cpp{args.chunks_per_process}"
    out = f"results/{device}_timings{suffix}.csv"
    with open(out, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print(f"\nSaved {out} and results/{device}_device_info.json")


if __name__ == "__main__":
    main()
