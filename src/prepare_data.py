"""Load the hotel reviews, turn star ratings into sentiment labels, and save the splits."""
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]
ASPECTS = ["cleanliness", "value", "location", "rooms", "sleep_quality"]
TRAIN_CAP = 4000          # max training reviews per class (keeps training balanced and fast)
SEED = 42
OUT_DIR = Path("data/splits")


def star_to_label(stars: float) -> int:
    """1–2 stars → negative (0), 3 stars → neutral (1), 4–5 stars → positive (2)."""
    if stars <= 2:
        return 0
    return 1 if stars < 4 else 2


def load_and_label() -> pd.DataFrame:
    """Download the dataset, keep the needed columns, and add sentiment labels."""
    df = load_dataset("jniimi/tripadvisor-review-rating", split="train").to_pandas()
    df = df.dropna(subset=["review", "overall"])[["hotel_id", "review", "overall", *ASPECTS]]
    df = df.rename(columns={"review": "text"})
    df["label"] = df["overall"].map(star_to_label)
    df["sentiment"] = df["label"].map(dict(enumerate(LABELS)))
    return df


def split_and_save(df: pd.DataFrame) -> None:
    """Stratified 80/10/10 split, balanced training set, and a 200-review test subset."""
    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)
    test_200, _ = train_test_split(test, train_size=200, stratify=test["label"], random_state=SEED)

    # Balance only the training set; val/test keep the real-world class mix
    train = pd.concat(group.sample(min(len(group), TRAIN_CAP), random_state=SEED)
                      for _, group in train.groupby("label"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in {"train": train, "val": val, "test": test, "test_200": test_200}.items():
        part.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(name, len(part), part["sentiment"].value_counts().to_dict())


if __name__ == "__main__":
    split_and_save(load_and_label())
