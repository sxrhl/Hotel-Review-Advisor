"""Run all prompt versions (S, A, D) on their review sets and cache the raw outputs."""
from pathlib import Path

import pandas as pd

from llm_client import ask

ASPECTS = ["cleanliness", "value", "location", "rooms", "sleep_quality"]
OUT_DIR = Path("results/llm_outputs")
SEED = 42


def run(version: str, reviews: pd.DataFrame) -> None:
    """Fill the prompt template for every review and save the model's answers."""
    out_file = OUT_DIR / f"{version}.csv"
    if out_file.exists():          # never pay twice for the same run
        return
    template = Path(f"prompts/{version}.txt").read_text()
    if "<PASTE" in template:       # few-shot examples not filled in yet
        raise ValueError(f"Fill in the example placeholders in prompts/{version}.txt first")
    answers = [ask(template.replace("{review}", text)) for text in reviews["text"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reviews.assign(raw_output=answers).to_csv(out_file, index=False)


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
    for version in ["S0", "S1", "S2", "S3"]:     # E1: sentiment
        run(version, test_200)
    for version in ["A1", "A2"]:                 # E3: issue detection
        run(version, issue_reviews(test))
    for version in ["D1", "D2"]:                 # E4: reply quality
        run(version, reply_reviews(test))
