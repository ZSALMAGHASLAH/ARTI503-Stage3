"""Sequential text analysis (Stage 1 baseline).

Same algorithm as the Stage 1 notebook: reviews are processed one at a time
by a single process.

Run:  python sequential.py
"""
import time

from text_analysis import load_reviews, count_chunk, combine_results, print_results


def sequential_text_analysis(reviews):
    """Process all reviews in one process, one review at a time."""
    return combine_results([count_chunk(reviews)])


if __name__ == "__main__":
    reviews = load_reviews()
    start = time.perf_counter()
    results = sequential_text_analysis(reviews)
    elapsed = time.perf_counter() - start
    print_results(results, "Sequential Results")
    print(f"Execution Time: {elapsed:.4f} seconds")
