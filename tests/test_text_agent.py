"""
Tests for agents/text_agent.py: mock mode and real mode.

None of these call the real Gemini API (real-mode tests use a fake),
so they're free and work offline.

Run with:  pytest tests/test_text_agent.py
"""

import pytest

import config
from agents import text_agent
from agents.text_agent import TextAgentError, write_text
from llm import LLMError
from models import Stop, TripPlan


def two_stop_plan() -> TripPlan:
    return TripPlan(
        trip_text="Mobile, AL -> Biloxi, MS",
        stops=[
            Stop(name="Mobile, AL", attractions=["USS Alabama"], video_prompt="Push-in on the battleship."),
            Stop(name="Biloxi, MS", attractions=["Biloxi Lighthouse"], video_prompt="Orbit the lighthouse."),
        ],
    )


@pytest.fixture
def mock_mode(monkeypatch):
    monkeypatch.setattr(config, "MOCK_MODE", True)


@pytest.fixture
def fake_gemini(monkeypatch):
    """Real mode, but ask_json returns a canned answer and records the prompt."""
    monkeypatch.setattr(config, "MOCK_MODE", False)
    prompts = []

    def install(answer):
        def fake_ask_json(prompt, schema):
            prompts.append(prompt)
            if isinstance(answer, Exception):
                raise answer
            return answer
        monkeypatch.setattr(text_agent, "ask_json", fake_ask_json)
        return prompts

    return install


# ---------- Mock mode ----------

def test_mock_fills_description_and_short_narrations(mock_mode):
    original = two_stop_plan()

    plan = write_text(original)

    assert plan.problems(need_text=True) == []
    assert all(len(s.narration.split()) <= config.NARRATION_MAX_WORDS for s in plan.stops)
    assert original.stops[0].narration == ""  # input plan not changed


# ---------- Real mode (fake Gemini) ----------

def test_real_mode_uses_gemini_text(fake_gemini):
    prompts = fake_gemini({
        "description": "A Gulf Coast drive from a battleship to a lighthouse.",
        "narrations": ["Mobile's mighty battleship guards the bay.", "Biloxi's lighthouse shines on the Gulf."],
    })

    plan = write_text(two_stop_plan())

    assert plan.description == "A Gulf Coast drive from a battleship to a lighthouse."
    assert [s.narration for s in plan.stops] == [
        "Mobile's mighty battleship guards the bay.",
        "Biloxi's lighthouse shines on the Gulf.",
    ]
    assert "Biloxi, MS" in prompts[0]
    assert f"at most {config.NARRATION_MAX_WORDS} words" in prompts[0]


def test_real_mode_trims_narration_that_is_too_long(fake_gemini):
    too_long = " ".join(["word"] * (config.NARRATION_MAX_WORDS + 10))
    fake_gemini({"description": "A trip.", "narrations": [too_long, "Short one."]})

    plan = write_text(two_stop_plan())

    assert len(plan.stops[0].narration.split()) == config.NARRATION_MAX_WORDS


def test_real_mode_wrong_number_of_narrations_is_an_error(fake_gemini):
    fake_gemini({"description": "A trip.", "narrations": ["Only one."]})

    with pytest.raises(TextAgentError, match="2 narrations"):
        write_text(two_stop_plan())


def test_real_mode_gemini_failure_becomes_text_agent_error(fake_gemini):
    fake_gemini(LLMError("Gemini is busy right now"))

    with pytest.raises(TextAgentError, match="Gemini is busy"):
        write_text(two_stop_plan())


def test_plan_with_no_stops_is_rejected(mock_mode):
    with pytest.raises(TextAgentError, match="no stops"):
        write_text(TripPlan(trip_text="nowhere"))
