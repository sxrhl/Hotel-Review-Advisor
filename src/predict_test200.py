"""Save the fine-tuned model's predictions on test_200 for the E1 comparison."""
from pathlib import Path

import pandas as pd
from transformers import pipeline

MODEL_ID = "sxrhl/reviewsense-distilbert-hotel-sentiment"
MAX_LEN = 256     # same limit as in training

classifier = pipeline("text-classification", model=MODEL_ID)
df = pd.read_csv("data/splits/test_200.csv")
results = classifier(df["text"].tolist(), truncation=True, max_length=MAX_LEN)
df["pred"] = [r["label"] for r in results]

Path("results").mkdir(exist_ok=True)
df.to_csv("results/finetuned_test_200.csv", index=False)
print("Saved results/finetuned_test_200.csv")
