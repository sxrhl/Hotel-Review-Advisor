"""Shared helper for reading JSON answers from the LLM."""
import json
import re


def extract_json(raw: str) -> dict | None:
    """Return the JSON object inside an LLM answer (it may be wrapped in ``` fences)."""
    match = re.search(r"\{.*\}", str(raw), re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None
