"""Parallel text analysis using Python multiprocessing (Stage 3).

Parallelisation technique: data parallelism with a reduction.
  1. Data partitioning: the list of reviews is split into equal,
     non-overlapping chunks (split_chunks).
  2. Task division: a Pool of worker processes runs the same analysis
     (count_chunk) on different chunks at the same time.
  3. Synchronisation: each worker keeps its OWN local counters, so no
     shared data is modified during counting (no race conditions, no locks).
  4. Reduction: the main process merges the partial results
     (combine_results) into the final output.

Run:  python parallel.py            (uses all CPU cores)
      python parallel.py 4          (uses 4 processes)
"""
import os
import sys
import time
from multiprocessing import Pool

from sequential import sequential_text_analysis
from text_analysis import (load_reviews, count_chunk, combine_results,
                           same_results, print_results)


def split_chunks(items, n_chunks):
    """Split a list into n_chunks nearly equal, non-overlapping parts."""
    n_chunks = max(1, min(n_chunks, len(items)))
    size, extra = divmod(len(items), n_chunks)
    chunks, start = [], 0
    for i in range(n_chunks):
        end = start + size + (1 if i < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


def parallel_text_analysis(reviews, n_processes, chunks_per_process=1):
    """Analyse reviews in parallel and return the same output as Stage 1.

    chunks_per_process = 1 gives each process one large chunk (static
    distribution, as in Assignment 2). Larger values create more, smaller
    chunks, so a process that finishes early can take the next chunk
    (better load balancing, slightly more overhead).
    """
    chunks = split_chunks(reviews, n_processes * chunks_per_process)
    with Pool(processes=n_processes) as pool:
        partials = pool.map(count_chunk, chunks, chunksize=1)
    return combine_results(partials)


if __name__ == "__main__":
    # On Windows, multiprocessing code must run inside this block
    n_processes = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    reviews = load_reviews()

    start = time.perf_counter()
    par = parallel_text_analysis(reviews, n_processes)
    t_par = time.perf_counter() - start
    print_results(par, f"Parallel Results ({n_processes} processes)")
    print(f"Execution Time: {t_par:.4f} seconds")

    # Correctness check against the sequential baseline
    start = time.perf_counter()
    seq = sequential_text_analysis(reviews)
    t_seq = time.perf_counter() - start
    print(f"\nSequential time: {t_seq:.4f} s | Speedup: {t_seq / t_par:.2f}")
    print("Correct (identical to sequential):", same_results(seq, par))
