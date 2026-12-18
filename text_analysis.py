"""Shared code for the sequential and parallel versions.

The tokenizer, keywords and output format are identical to the Stage 1
sequential notebook, so both versions produce directly comparable results.
"""
import os
import re
from collections import Counter

import pandas as pd

# Same settings as the Stage 1 notebook
TOKEN_PATTERN = re.compile(r"\b\w+\b")
KEYWORDS = {"good", "bad", "excellent", "poor"}

# Input sizes used in Stage 1 and Assignment 2 (None = full dataset)
INPUT_SIZES = [10000, 50000, 100000, 300000, None]


def load_reviews(path="Reviews.csv"):
    """Load the review texts as a list of strings (same as Stage 1).

    Uses Reviews.csv in this folder if it exists; otherwise downloads the
    dataset with kagglehub (the same source used in the Stage 1 notebook).
    """
    if not os.path.exists(path):
        import kagglehub
        folder = kagglehub.dataset_download("snap/amazon-fine-food-reviews")
        path = os.path.join(folder, "Reviews.csv")
    df = pd.read_csv(path, usecols=["Text"])
    return df["Text"].dropna().astype(str).tolist()


def count_chunk(reviews):
    """Analyse one list of reviews and return PARTIAL (local) results.

    This is the work done by each worker process. Every worker uses its own
    local Counters, so no data is shared between processes while counting
    (no race conditions and no locks needed).
    """
    word_counts = Counter()
    keyword_counts = Counter()
    total_words = 0

    for review in reviews:
        words = TOKEN_PATTERN.findall(review.lower())
        total_words += len(words)
        word_counts.update(words)
        keyword_counts.update(word for word in words if word in KEYWORDS)

    return total_words, word_counts, keyword_counts, len(reviews)


def combine_results(partials):
    """Reduction step: merge the partial results into the final output.

    Returns the same dictionary as the Stage 1 sequential_text_analysis().
    """
    word_counts = Counter()
    keyword_counts = Counter()
    total_words = 0
    total_reviews = 0

    for part_words, part_counts, part_keywords, part_reviews in partials:
        total_words += part_words
        total_reviews += part_reviews
        word_counts.update(part_counts)
        keyword_counts.update(part_keywords)

    return {
        "total_reviews": total_reviews,
        "total_words": total_words,
        "unique_words": len(word_counts),
        "average_words": total_words / total_reviews if total_reviews > 0 else 0,
        "word_frequencies": word_counts,
        "keyword_counts": keyword_counts,
    }


def same_results(a, b):
    """Correctness check: True if two result dictionaries are identical."""
    return (a["total_reviews"] == b["total_reviews"]
            and a["total_words"] == b["total_words"]
            and a["unique_words"] == b["unique_words"]
            and a["word_frequencies"] == b["word_frequencies"]
            and a["keyword_counts"] == b["keyword_counts"])


def print_results(results, title):
    print(f"\n===== {title} =====")
    print("Total Reviews:", results["total_reviews"])
    print("Total Words:", results["total_words"])
    print("Unique Words:", results["unique_words"])
    print("Average Words:", round(results["average_words"], 2))
    print("Top 10 Words:", results["word_frequencies"].most_common(10))
    print("Keyword Counts:", dict(results["keyword_counts"]))
