"""Thin wrapper around any OpenAI-compatible LLM API (Groq, Ollama, Gemini) so every script calls the model the same way."""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Provider settings come from .env, so switching provider needs no code changes
client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"], max_retries=5)
MODEL = os.environ["LLM_MODEL"]                               # record the exact name in the report
PAUSE_SECONDS = float(os.getenv("LLM_PAUSE_SECONDS", "0"))    # wait between calls to respect free-tier rate limits


def ask(prompt: str) -> str:
    """Send one prompt at temperature 0 (repeatable results) and return the text."""
    response = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "user", "content": prompt}])
    time.sleep(PAUSE_SECONDS)
    return response.choices[0].message.content.strip()
