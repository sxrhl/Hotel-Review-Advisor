"""Score cached LLM outputs and fine-tuned predictions against the true labels."""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from utils import extract_json

LABELS = ["negative", "neutral", "positive"]
ASPECTS = ["cleanliness", "value", "location", "rooms", "sleep_quality"]


def parse_label(raw: str) -> str:
    """Extract a sentiment label from plain-word or JSON answers; else 'unparsable'."""
    data = extract_json(raw)
    text = str(data.get("label", "")) if data else str(raw)
    word = text.lower().strip(" .\"'")
    return word if word in LABELS else "unparsable"


def score_sentiment(name: str, y_true: pd.Series, y_pred: pd.Series) -> dict:
    """E1: accuracy and macro-F1 over all rows; unparsable answers count as wrong."""
    return {"method": name,
            "accuracy": round(accuracy_score(y_true, y_pred), 3),
            "macro_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="macro"), 3),
            "unparsable_%": round((y_pred == "unparsable").mean() * 100, 1)}


def score_aspects(df: pd.DataFrame) -> float:
    """E3: share of reviews whose predicted main issue is an aspect the guest rated ≤ 2."""
    hits = []
    for _, row in df.iterrows():
        low_rated = {a for a in ASPECTS if pd.notna(row[a]) and row[a] <= 2}
        answer = extract_json(row["raw_output"]) or {}
        hits.append(answer.get("main_issue") in low_rated)
    return round(sum(hits) / len(hits), 3)


if __name__ == "__main__":
    rows = []
    for version in ["S0", "S1", "S2", "S3"]:
        df = pd.read_csv(f"results/llm_outputs/{version}.csv")
        rows.append(score_sentiment(version, df["sentiment"], df["raw_output"].map(parse_label)))
    # Score the fine-tuned model on exactly the reviews the S prompts saw
    ft = pd.read_csv("results/finetuned_test_200.csv")
    ft = ft[ft["text"].isin(df["text"])]
    rows.append(score_sentiment("Fine-tuned DistilBERT", ft["sentiment"], ft["pred"]))
    print(f"Sentiment comparison on {len(ft)} reviews")
    table = pd.DataFrame(rows)
    table.to_csv("results/E1_comparison.csv", index=False)
    print(table.to_string(index=False))

    for version in ["A1", "A2"]:
        df = pd.read_csv(f"results/llm_outputs/{version}.csv")
        print(version, "main-issue hit rate:", score_aspects(df))
