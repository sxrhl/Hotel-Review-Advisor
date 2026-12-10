# ReviewSense: Hotel Guest Feedback Chatbot

ReviewSense is a chatbot that reads hotel guests' messages, detects how they feel, and replies
helpfully. A DistilBERT model, fine-tuned on public TripAdvisor hotel reviews, classifies each
message as **negative**, **neutral**, or **positive**. An LLM then identifies the main issue
(cleanliness, rooms, value, location, or sleep quality) and drafts a calm, polite reply.
The chat interface is built with **Gradio**.

The project also compares **fine-tuning vs prompt engineering** on the same test data, and
evaluates the LLM's issue detection against the guests' own aspect ratings.

> Student project for the *Mastering Prompt Engineering for Generative AI* course.
> ReviewSense is a demo: it is not affiliated with any real hotel or with any existing product
> of the same name, and it does not collect personal data.

---

## How it works

```
Guest message (Gradio chat window)
        │
        ▼
Fine-tuned DistilBERT  ──►  sentiment: negative / neutral / positive
        │
        ▼
LLM prompt (C1)        ──►  main issue + polite reply (JSON)
        │
        ▼
Reply shown in the chat, with the detected sentiment and issue
```

| Part | What it does |
|---|---|
| **A. Fine-tuning** | Fine-tunes `distilbert-base-uncased` for 3-class sentiment on hotel reviews |
| **B. Prompt engineering** | Prompt versions for sentiment (S0–S3), issue detection (A1–A2) and replies (D1–D2), compared and evaluated |
| **C. Chatbot** | Gradio chat app (`app.py`) that combines the fine-tuned model and the LLM |

---

## Model

Fine-tuned model on Hugging Face: [sxrhl/reviewsense-distilbert-hotel-sentiment](https://huggingface.co/sxrhl/reviewsense-distilbert-hotel-sentiment)

---

## Dataset

- **Source:** [`jniimi/tripadvisor-review-rating`](https://huggingface.co/datasets/jniimi/tripadvisor-review-rating) on Hugging Face,
  an English version of the TripAdvisor hotel review data originally distributed by Li, Ott & Cardie (2013).
- **Used columns:** `review`, `overall` (star rating), and the aspect ratings `cleanliness`, `value`,
  `location`, `rooms`, `sleep_quality`.
- **Labels:** created from star ratings: 1–2★ = negative, 3★ = neutral, 4–5★ = positive.
- **Splits:** stratified 80/10/10; the training set is balanced (max 4,000 reviews per class);
  validation and test keep the natural class mix.
- **License:** see the dataset card (Apache-2.0, following the original source's policy).
  The data is **not** included in this repo; `src/prepare_data.py` downloads it and recreates the splits.

---

## Repository structure

```
├── app.py                      # Gradio chat app
├── notebooks/
│   ├── 01_explore.ipynb        # class balance, review length, aspect ratings
│   └── 02_finetune.ipynb       # fine-tuning + test evaluation (Google Colab, GPU)
├── prompts/                    # S0–S3, A1–A2, D1–D2, C1 prompt versions
├── src/
│   ├── prepare_data.py         # download, label, balance and split the data
│   ├── utils.py                # shared JSON reader for LLM answers
│   ├── llm_client.py           # single place for LLM API calls
│   ├── run_prompts.py          # runs all prompt versions and caches outputs
│   ├── predict_test200.py      # fine-tuned model predictions for comparison
│   └── evaluate.py             # metrics for sentiment and issue detection
├── results/                    # tables, figures, error analysis, screenshots
├── requirements.txt
└── .env.example                # names of the required API keys
```

---

## Setup

**Requirements:** Python 3.10+, a Google account (Colab, for fine-tuning), and an OpenAI-compatible LLM
(a free Groq API key, or Ollama running locally).

```bash
# 1. Clone and install
git clone https://github.com/sxrhl/Hotel-Review-Advisor.git
cd Hotel-Review-Advisor
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Add your keys
cp .env.example .env              # Windows: copy .env.example .env — then fill in the LLM settings
```

---

## How to run

```bash
# Prepare the data (creates data/splits/)
python src/prepare_data.py

# Fine-tune the model: open notebooks/02_finetune.ipynb in Google Colab (GPU runtime)
# The trained model is published at: https://huggingface.co/sxrhl/reviewsense-distilbert-hotel-sentiment

# Run the prompt experiments and the evaluation
python src/run_prompts.py
python src/predict_test200.py
python src/evaluate.py

# Start the chat app, then open the local address it prints
python app.py
```

---

## Results

<!-- Fill in after running src/evaluate.py and scoring the replies -->

| Method (same 200 test reviews) | Accuracy | Macro-F1 | Unparsable |
|---|---|---|---|
| S0: naive prompt | | | |
| S1: direction + format | | | |
| S2: few-shot | | | |
| S3: reasoning + JSON | | | |
| **Fine-tuned DistilBERT** | | | — |

| Evaluation | Result |
|---|---|
| Fine-tuned model on full test set (20,130 reviews) | accuracy 0.845 · macro-F1 0.762 |
| Issue detection hit rate: A1 → A2 | |
| Reply quality rubric (out of 4): D1 → D2 | |

**Key findings:** <!-- 2–3 sentences, e.g., which method won and the most common error type -->

![Confusion matrix](results/confusion_matrix.png)

![ReviewSense chat app](results/app_screenshot.png)

---

## Limitations

- Sentiment labels come from star ratings, which don't always match the review text.
- Long reviews are cut at 256 tokens.
- Guests don't always write about the aspects they rated low.
- Evaluation sets for prompts are small (200 reviews) to stay within free LLM limits.
- The neutral class is the hardest: many positive reviews are predicted as neutral.
- The chat app runs locally as a demo; it is not connected to a messaging platform.

**Future work:** connect the bot to WhatsApp or an automation tool such as n8n, fine-tune an
aspect-level model, and support more languages.

---

## Ethics

- Uses public reviews only; no personal data is collected or stored.
- The app states it is a student demo and is not affiliated with any hotel.
- Replies never promise refunds, discounts or upgrades, and never ask for sensitive data.

---

## Tools

DistilBERT · Hugging Face Transformers & Datasets · Google Colab · scikit-learn ·
<YOUR LLM MODEL NAME> · Gradio

## Author

Sara · Software Engineering, Bahçeşehir University · Course project, December 2026
