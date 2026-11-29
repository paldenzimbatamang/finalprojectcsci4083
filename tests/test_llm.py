"""
Tests for llm.py, the shared "ask Gemini for JSON" helper.

These use a fake Gemini client, so they're free and work offline.

Run with:  pytest tests/test_llm.py
"""

import pytest
from google.genai import errors

import config
import llm
from llm import LLMError, ask_json

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    """Plays back a list of outcomes: a string is a reply, an exception is raised."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)


class FakeClient:
    def __init__(self, outcomes):
        self.models = FakeModels(outcomes)


@pytest.fixture
def fake_gemini(monkeypatch):
    """Returns a function that installs a FakeClient with the given outcomes."""
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)  # don't really wait in tests

    def install(*outcomes):
        client = FakeClient(outcomes)
        monkeypatch.setattr(llm, "_client", lambda: client)
        return client

    return install


def busy_error():
    return errors.ServerError(503, {"error": {"message": "high demand", "status": "UNAVAILABLE"}})


def test_returns_parsed_json_and_sends_schema(fake_gemini):
    client = fake_gemini('{"answer": "ok"}')

    assert ask_json("Say ok", SCHEMA) == {"answer": "ok"}

    call = client.models.calls[0]
    assert call["model"] == config.GEMINI_MODEL
    assert call["contents"] == "Say ok"
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].response_json_schema == SCHEMA


def test_retries_once_when_gemini_is_busy(fake_gemini):
    client = fake_gemini(busy_error(), '{"answer": "ok"}')

    assert ask_json("Say ok", SCHEMA) == {"answer": "ok"}
    assert len(client.models.calls) == 2


def test_gives_clear_error_when_gemini_stays_busy(fake_gemini):
    fake_gemini(busy_error(), busy_error())

    with pytest.raises(LLMError, match="Gemini is busy"):
        ask_json("Say ok", SCHEMA)


def test_bad_request_is_not_retried(fake_gemini):
    bad_key = errors.ClientError(400, {"error": {"message": "API key not valid", "status": "INVALID_ARGUMENT"}})
    client = fake_gemini(bad_key)

    with pytest.raises(LLMError, match="API key not valid"):
        ask_json("Say ok", SCHEMA)
    assert len(client.models.calls) == 1


def test_reply_that_is_not_json_gives_clear_error(fake_gemini):
    fake_gemini("Sure! Here is your answer: ok")

    with pytest.raises(LLMError, match="not valid JSON"):
        ask_json("Say ok", SCHEMA)
