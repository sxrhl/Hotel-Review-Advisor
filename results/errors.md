# E2: Error analysis of the fine-tuned model (10 wrong test predictions)

Source: `test_predictions.csv` rows where `sentiment` ≠ `pred`.
Error types: sarcasm · mixed opinion · 3★/4★ boundary · label noise (stars don't match text) · long review cut at 256 tokens · other

| # | Review (first ~20 words) | True | Predicted | Error type | Why the model got it wrong (1 line) |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |
| 4 | | | | | |
| 5 | | | | | |
| 6 | | | | | |
| 7 | | | | | |
| 8 | | | | | |
| 9 | | | | | |
| 10 | | | | | |

**Summary:** <!-- most common error type and what it suggests -->
