"""
Tests for llm.py, the shared "ask the model for JSON" helper.

These use a fake httpx.post, so they're free and work offline.

Run with:  pytest tests/test_llm.py
"""

import json

import httpx
import pytest

import llm
from llm import LLMError, ask_json

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


def reply(content):
    """A 200 response from OpenRouter whose message text is `content`."""
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def error_reply(status, message):
    return httpx.Response(status, json={"error": {"message": message}})


@pytest.fixture
def fake_openrouter(monkeypatch):
    """Returns a function that plays back the given responses and records each request."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)  # don't really wait in tests

    def install(*responses):
        calls = []
        queue = list(responses)

        def fake_post(url, json, headers, timeout):
            calls.append({"url": url, "json": json, "headers": headers})
            return queue.pop(0)

        monkeypatch.setattr(httpx, "post", fake_post)
        return calls

    return install


def test_returns_parsed_json_and_sends_schema(fake_openrouter):
    calls = fake_openrouter(reply(json.dumps({"answer": "ok"})))

    assert ask_json("Say ok", SCHEMA, model="deepseek/test") == {"answer": "ok"}

    sent = calls[0]
    assert sent["url"] == llm.CHAT_URL
    assert sent["headers"]["Authorization"] == "Bearer test-key"
    assert sent["json"]["model"] == "deepseek/test"
    assert sent["json"]["messages"] == [{"role": "user", "content": "Say ok"}]
    assert sent["json"]["response_format"]["json_schema"]["schema"] == SCHEMA
    assert sent["json"]["provider"] == {"require_parameters": True, "sort": "throughput"}
    assert sent["json"]["reasoning"] == {"enabled": False}


def test_retries_once_when_model_is_busy(fake_openrouter):
    calls = fake_openrouter(error_reply(503, "overloaded"), reply('{"answer": "ok"}'))

    assert ask_json("Say ok", SCHEMA, model="deepseek/test") == {"answer": "ok"}
    assert len(calls) == 2


def test_gives_clear_error_when_model_stays_busy(fake_openrouter):
    fake_openrouter(error_reply(429, "slow down"), error_reply(429, "slow down"))

    with pytest.raises(LLMError, match="text model is busy"):
        ask_json("Say ok", SCHEMA, model="deepseek/test")


def test_bad_request_is_not_retried(fake_openrouter):
    calls = fake_openrouter(error_reply(402, "Insufficient credits"))

    with pytest.raises(LLMError, match="Insufficient credits"):
        ask_json("Say ok", SCHEMA, model="deepseek/test")
    assert len(calls) == 1


def test_reply_that_is_not_json_gives_clear_error(fake_openrouter):
    fake_openrouter(reply("Sure! Here is your answer: ok"))

    with pytest.raises(LLMError, match="not valid JSON"):
        ask_json("Say ok", SCHEMA, model="deepseek/test")


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        ask_json("Say ok", SCHEMA, model="deepseek/test")


def test_per_stop_schema_demands_exactly_one_text_per_stop():
    schema = llm.per_stop_schema(2)

    assert schema["required"] == ["stop_1", "stop_2"]
    assert schema["additionalProperties"] is False
    assert llm.per_stop_values({"stop_2": " B ", "stop_1": "A"}, 2) == ["A", "B"]
    with pytest.raises(KeyError):
        llm.per_stop_values({"stop_1": "A"}, 2)
