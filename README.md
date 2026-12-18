# Accelerating Large-Scale Text Analysis Using Parallel Computing

ARTI 503 – Parallel Architecture and Programming · Section 9FA3, Team 3 · Stage 3

Sequential and parallel text analysis of the Amazon Fine Food Reviews dataset
(568,454 reviews): tokenization, word frequency counting, keyword counting
("good", "bad", "excellent", "poor") and basic statistics.

## Files

| File | Purpose |
|---|---|
| `text_analysis.py` | Shared code: data loading, tokenizer, counting, result merging, correctness check |
| `sequential.py` | Sequential baseline (same algorithm and output as the Stage 1 notebook) |
| `parallel.py` | Parallel version using Python `multiprocessing.Pool` |
| `benchmark.py` | Runs sequential vs parallel for all input sizes and process counts, records the hardware and checks correctness |
| `analysis.py` | Speed-up, efficiency and Karp–Flatt tables and charts, comparing both CPUs |

## How to run (VS Code)

```bash
pip install -r requirements.txt
python sequential.py          # sequential baseline
python parallel.py 8          # parallel version with 8 processes (+ correctness check)
python benchmark.py           # full benchmark: 5 sizes x 1/2/4/8 processes x 3 repeats
python analysis.py            # tables and charts from all files in results/
```

The dataset is loaded from `Reviews.csv` in this folder if it exists; otherwise
it is downloaded automatically with `kagglehub` (as in Stage 1).

Run the scripts from the terminal as `.py` files. On Windows, Python
multiprocessing does not work reliably inside Jupyter notebook cells.

### Benchmark options

```bash
python benchmark.py --sizes 10000 50000 --repeats 1   # quick test
python benchmark.py --processes 1 2 4 8 16            # other process counts
python benchmark.py --chunks-per-process 4            # optional load-balancing test
```

Each laptop produces `results/<CPU name>_timings.csv` and
`results/<CPU name>_device_info.json`. Put the files from both laptops in one
`results/` folder before running `analysis.py`.

## Parallelisation technique

* **Framework:** Python `multiprocessing` (separate processes, so CPU-bound work
  is not limited by the Global Interpreter Lock).
* **Data partitioning:** the reviews are split into equal, non-overlapping
  chunks (`split_chunks`), one per process by default.
* **Task division:** every worker runs the same analysis (`count_chunk`) on its
  own chunk (data parallelism).
* **Synchronisation:** each worker uses its own local `Counter` objects, so no
  shared data is modified during counting. No locks are needed, and no race
  conditions are possible (Assignment 2 showed that shared counters without
  locks lose updates).
* **Reduction:** the main process merges the partial results
  (`combine_results`).
* **Correctness:** `same_results` checks that the parallel output is identical
  to the sequential output (totals, unique words, every word frequency and the
  keyword counts) for every run.

## Changes from the Stage 1 sequential code

1. The counting loop was moved into `count_chunk`, so the same function can be
   used by one process (sequential) or many (parallel).
2. The result-building code was moved into `combine_results`, which also merges
   partial results from several processes.
3. The sequential version now calls `count_chunk` once on all reviews, so both
   versions use exactly the same tokenizer, keywords and counting logic.
4. The code was converted from a notebook to `.py` scripts, with the
   multiprocessing code inside `if __name__ == "__main__":` as required on Windows.

## Timing boundaries

Execution time is measured with `time.perf_counter()` around the analysis only.
Data loading is excluded. Parallel times include creating the process pool,
splitting the data, sending the chunks to the workers and merging the results.
Each configuration is run 3 times, and the average and standard deviation are
reported.
