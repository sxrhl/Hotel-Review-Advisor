# Hotel-Review-Advisor
ReviewSense is a chatbot that reads hotel guests' messages, detects how they feel, and replies helpfully. A DistilBERT model, fine-tuned on public TripAdvisor hotel reviews, classifies each message as negative, neutral, or positive. An LLM then identifies the main issue (cleanliness, rooms, value, location, or sleep quality) and drafts a calm, polite reply. The chat interface is built with Gradio.

The project also compares fine-tuning vs prompt engineering on the same test data, and evaluates the LLM's issue detection against the guests' own aspect ratings.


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


Repository Structure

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
