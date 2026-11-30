"""
llm.py - one small helper that asks a language model a question and gets JSON back.

Used by the planner, scene director, and text agents, so the key check,
retry, and error messages live in ONE place instead of three.

Provider: cheap Chinese models (a different one per agent) through OpenRouter's chat API.
Each agent passes its own model (config.PLANNER_MODEL, DIRECTOR_MODEL,
TEXT_MODEL).

WHY JSON with a schema: we tell the model the exact shape we want (for
example "a list of stops, each with a name"), so we can read the answer with
json.loads() instead of guessing at free-form text. Each agent still checks
the answer itself, because we never fully trust data from outside.
"""

import json
import time

import config

CHAT_URL = f"{config.OPENROUTER_URL}/chat/completions"

# OpenRouter or the model host is sometimes briefly busy.
# One retry after a short wait fixes most of those.
BUSY_CODES = {429, 500, 502, 503}
RETRY_WAIT_SECONDS = 5
TIMEOUT_SECONDS = 120


class LLMError(Exception):
    """A problem talking to the language model, in plain English."""


def ask_json(prompt: str, schema: dict, model: str) -> dict:
    """
    Send `prompt` to `model` and return its answer as a Python dict.

    schema: a JSON Schema describing the answer's shape.
    model:  which OpenRouter model answers (each agent uses its own).
    Raises LLMError with a readable message if the model fails or answers badly.
    """
    import httpx  # imported here so mock mode never needs it

    request = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
        # Only hosts that really follow the schema, and the fastest of those.
        # WHY not the cheapest host: it "thinks" first and took 11s per call
        # instead of 1.4s, to save a fraction of a cent.
        "provider": {"require_parameters": True, "sort": "throughput"},
        "reasoning": {"enabled": False},  # short JSON answers don't need thinking time
    }
    headers = {"Authorization": f"Bearer {config.get_api_key('OPENROUTER_API_KEY')}"}
    for attempt in (1, 2):
        try:
            response = httpx.post(CHAT_URL, json=request, headers=headers, timeout=TIMEOUT_SECONDS)
        except httpx.HTTPError as error:
            raise LLMError(f"Couldn't reach OpenRouter ({error}). Check your internet connection.") from error
        if response.status_code in BUSY_CODES and attempt == 1:
            print(f"[llm] Busy (error {response.status_code}); retrying in {RETRY_WAIT_SECONDS} seconds...")
            time.sleep(RETRY_WAIT_SECONDS)
            continue
        break

    if response.status_code in BUSY_CODES:
        raise LLMError(
            f"The text model is busy right now (error {response.status_code}). Wait a minute and try "
            "again, or run with --mock."
        )
    if response.status_code >= 400:
        raise LLMError(f"OpenRouter refused the request (error {response.status_code}): {_error_message(response)}")

    try:
        return json.loads(response.json()["choices"][0]["message"]["content"])
    except (ValueError, KeyError, IndexError, TypeError) as error:  # ValueError covers bad JSON
        raise LLMError("The model's answer was not valid JSON. Try again.") from error


def _error_message(response) -> str:
    """OpenRouter's own explanation, e.g. "Insufficient credits"."""
    try:
        return response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return response.text[:200]


def per_stop_schema(count: int) -> dict:
    """
    JSON Schema for exactly one text per stop: {"stop_1": "...", "stop_2": "..."}.

    WHY not a plain list: the model sometimes writes one line per attraction
    instead of one per stop (asked for 2, got 4). With one required key per
    stop and no extra keys allowed, the count can't come out wrong.
    """
    keys = [f"stop_{n}" for n in range(1, count + 1)]
    return {"type": "object", "properties": {key: {"type": "string"} for key in keys},
            "required": keys, "additionalProperties": False}


def per_stop_values(answer: dict, count: int) -> list[str]:
    """Read a per_stop_schema answer as a list in stop order. KeyError if a stop is missing."""
    return [answer[f"stop_{n}"].strip() for n in range(1, count + 1)]
