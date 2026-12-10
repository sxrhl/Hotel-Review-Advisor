"""Run prompt versions (S, A, D) on their review sets and cache the raw outputs.

Usage:  python src/run_prompts.py            → run every version
        python src/run_prompts.py S0 S1 A1   → run only the listed versions
"""
import sys
import time
from pathlib import Path

import pandas as pd

from llm_client import ask

ASPECTS = ["cleanliness", "value", "location", "rooms", "sleep_quality"]
OUT_DIR = Path("results/llm_outputs")
SEED = 42
SENTIMENT_FRACTION = 0.5   # S prompts use a balanced half of test_200 (100 reviews) to fit a local CPU model


def run(version: str, reviews: pd.DataFrame) -> None:
    """Fill the prompt template for every review and save the model's answers."""
    out_file = OUT_DIR / f"{version}.csv"
    if out_file.exists():          # never run the same version twice
        print(f"{version}: already done, skipping")
        return
    template = Path(f"prompts/{version}.txt").read_text(encoding="utf-8")
    if "<PASTE" in template:       # few-shot examples not filled in yet
        raise ValueError(f"Fill in the example placeholders in prompts/{version}.txt first")

    start, answers = time.time(), []
    for i, text in enumerate(reviews["text"], start=1):
        answers.append(ask(template.replace("{review}", text)))
        if i % 10 == 0:            # progress every 10 reviews
            print(f"{version}: {i}/{len(reviews)} done ({time.time() - start:.0f}s)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reviews.assign(raw_output=answers).to_csv(out_file, index=False)
    print(f"{version}: saved {out_file}")


def sentiment_reviews(test_200: pd.DataFrame) -> pd.DataFrame:
    """E1 set: the same class mix as test_200, at SENTIMENT_FRACTION of its size."""
    return test_200.groupby("label").sample(frac=SENTIMENT_FRACTION, random_state=SEED)


def issue_reviews(test: pd.DataFrame, n: int = 60) -> pd.DataFrame:
    """E3 set: negative/neutral reviews where the guest rated at least one aspect ≤ 2."""
    has_low_aspect = (test[ASPECTS] <= 2).any(axis=1)   # missing ratings count as not low
    return test[(test["label"] < 2) & has_low_aspect].sample(n, random_state=SEED)


def reply_reviews(test: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """E4 set: negative reviews for the reply-quality rubric."""
    return test[test["label"] == 0].sample(n, random_state=SEED)


if __name__ == "__main__":
    test_200 = pd.read_csv("data/splits/test_200.csv")
    test = pd.read_csv("data/splits/test.csv")
    review_sets = {"S": sentiment_reviews(test_200),   # E1: sentiment
                   "A": issue_reviews(test),            # E3: issue detection
                   "D": reply_reviews(test)}            # E4: reply quality
    versions = sys.argv[1:] or ["S0", "S1", "S2", "S3", "A1", "A2", "D1", "D2"]
    for version in versions:
        run(version, review_sets[version[0]])
