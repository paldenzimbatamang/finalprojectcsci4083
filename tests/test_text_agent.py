"""
Tests for agents/text_agent.py.

None of these call the real Claude API, so they're free and work offline.
Real mode is tested with a fake Claude client that returns answers we choose.

Run with:  pytest tests/test_text_agent.py
"""

import json
from types import SimpleNamespace

import pytest

import config
from agents import text_agent
from agents.planner_agent import plan_route
from agents.text_agent import TextAgentError, write_text
from models import TripPlan


# ---------- Helpers ----------

def make_plan(monkeypatch):
    """A fake 3-stop Lake Tahoe plan from the mock planner."""
    monkeypatch.setattr(config, "MOCK_MODE", True)
    plan = plan_route("Lake Tahoe")
    monkeypatch.setattr(config, "MOCK_MODE", False)
    return plan


class FakeClient:
    """Pretends to be anthropic.Anthropic. Hands back the answers we give it, in order."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0
        self.messages = self  # so client.messages.create(...) works

    def create(self, **kwargs):
        self.calls += 1
        text = json.dumps(self.answers.pop(0))
        block = SimpleNamespace(type="text", text=text)
        return SimpleNamespace(stop_reason="end_turn", content=[block])


def use_fake_client(monkeypatch, client):
    monkeypatch.setattr(config, "get_api_key", lambda name: "fake-key")
    monkeypatch.setattr(text_agent.anthropic, "Anthropic", lambda **kwargs: client)


GOOD_ANSWER = {
    "description": "A sunny loop around Lake Tahoe.",
    "narrations": ["Emerald Bay glows turquoise.", "Sand Harbor has clear water.", "Heavenly rises above the lake."],
}


# ---------- Mock mode ----------

def test_mock_fills_in_everything(monkeypatch):
    plan = make_plan(monkeypatch)
    monkeypatch.setattr(config, "MOCK_MODE", True)
    plan = write_text(plan)
    assert plan.problems(need_text=True) == []


def test_no_stops_is_an_error(monkeypatch):
    monkeypatch.setattr(config, "MOCK_MODE", True)
    with pytest.raises(TextAgentError):
        write_text(TripPlan(trip_text="nowhere"))


# ---------- Real mode (with a fake Claude) ----------

def test_good_answer_fills_the_plan(monkeypatch):
    plan = make_plan(monkeypatch)
    use_fake_client(monkeypatch, FakeClient(GOOD_ANSWER))
    plan = write_text(plan)
    assert plan.description == "A sunny loop around Lake Tahoe."
    assert plan.stops[0].narration == "Emerald Bay glows turquoise."
    assert plan.problems(need_text=True) == []


def test_wrong_number_of_narrations_retries_once(monkeypatch):
    plan = make_plan(monkeypatch)
    bad = {"description": "A trip.", "narrations": ["Only one line."]}
    client = FakeClient(bad, GOOD_ANSWER)
    use_fake_client(monkeypatch, client)
    write_text(plan)
    assert client.calls == 2


def test_too_long_narration_retries_once(monkeypatch):
    plan = make_plan(monkeypatch)
    long_line = " ".join(["word"] * (config.NARRATION_MAX_WORDS + 5))
    bad = {"description": "A trip.", "narrations": [long_line, "Two.", "Three."]}
    client = FakeClient(bad, GOOD_ANSWER)
    use_fake_client(monkeypatch, client)
    write_text(plan)
    assert client.calls == 2


def test_two_bad_answers_give_a_clear_error(monkeypatch):
    plan = make_plan(monkeypatch)
    bad = {"description": "", "narrations": []}
    use_fake_client(monkeypatch, FakeClient(bad, bad))
    with pytest.raises(TextAgentError):
        write_text(plan)
