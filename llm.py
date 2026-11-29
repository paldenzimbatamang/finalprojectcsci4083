"""
llm.py - one small helper that asks Gemini a question and gets JSON back.

Used by the planner, scene director, and text agents, so the key check,
retry, and error messages live in ONE place instead of three.

Provider: Google Gemini (free tier), model config.GEMINI_MODEL.

WHY JSON with a schema: we tell Gemini the exact shape we want (for example
"a list of stops, each with a name"), so we can read the answer with
json.loads() instead of guessing at free-form text. Each agent still checks
the answer itself, because we never fully trust data from outside.
"""

import json
import time

import config

# Gemini's free tier is sometimes briefly busy (errors 429/500/503).
# One retry after a short wait fixes most of those.
BUSY_CODES = {429, 500, 503}
RETRY_WAIT_SECONDS = 5


class LLMError(Exception):
    """A problem talking to Gemini, in plain English."""


def ask_json(prompt: str, schema: dict) -> dict:
    """
    Send `prompt` to Gemini and return its answer as a Python dict.

    schema: a JSON Schema describing the answer's shape.
    Raises LLMError with a readable message if Gemini fails or answers badly.
    """
    from google.genai import errors, types  # imported here so mock mode never needs it

    request = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=schema,
    )
    client = _client()
    for attempt in (1, 2):
        try:
            response = client.models.generate_content(
                model=config.GEMINI_MODEL, contents=prompt, config=request
            )
            break
        except errors.APIError as error:
            if error.code in BUSY_CODES and attempt == 1:
                print(f"[gemini] Busy (error {error.code}); retrying in {RETRY_WAIT_SECONDS} seconds...")
                time.sleep(RETRY_WAIT_SECONDS)
                continue
            if error.code in BUSY_CODES:
                raise LLMError(
                    f"Gemini is busy right now (error {error.code}). Wait a minute and try "
                    "again, or run with --mock."
                ) from error
            raise LLMError(f"Gemini refused the request: {error.message or error}") from error

    try:
        return json.loads(response.text)
    except (TypeError, json.JSONDecodeError) as error:
        raise LLMError("Gemini's answer was not valid JSON. Try again.") from error


def _client():
    """Connect to Gemini with the key from .env."""
    from google import genai

    return genai.Client(api_key=config.get_api_key("GEMINI_API_KEY"))
