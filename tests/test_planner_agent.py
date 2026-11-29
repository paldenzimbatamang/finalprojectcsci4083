"""
Tests for agents/planner_agent.py, piece 1: input checks and mock mode.

None of these call the real Claude API, so they're free and work offline.

Run with:  pytest tests/test_planner_agent.py
"""

import pytest

import config
from agents import planner_agent
from agents.planner_agent import PlannerError, plan_route
from llm import LLMError


# ---------- Shared setup ----------

@pytest.fixture
def mock_mode(monkeypatch):
    """Turn mock mode on for one test (monkeypatch undoes it afterwards)."""
    monkeypatch.setattr(config, "MOCK_MODE", True)


@pytest.fixture
def real_mode(monkeypatch):
    """Turn mock mode off for one test."""
    monkeypatch.setattr(config, "MOCK_MODE", False)


# ---------- Input checks ----------

def test_empty_trip_is_rejected(mock_mode):
    with pytest.raises(PlannerError, match="Please type a trip"):
        plan_route("   ")


def test_very_long_trip_is_rejected(mock_mode):
    with pytest.raises(PlannerError, match="too long"):
        plan_route("x" * 501)


def test_input_is_checked_in_real_mode_too(real_mode):
    # The input check happens before the "not built yet" error.
    with pytest.raises(PlannerError, match="Please type a trip"):
        plan_route("")


# ---------- Mock mode ----------

def test_mock_route_keeps_stops_in_order(mock_mode):
    plan = plan_route("Mobile, AL -> Biloxi, MS -> New Orleans, LA")
    assert [s.name for s in plan.stops] == ["Mobile, AL", "Biloxi, MS", "New Orleans, LA"]
    assert plan.trip_text == "Mobile, AL -> Biloxi, MS -> New Orleans, LA"


def test_mock_single_destination_gives_three_spots(mock_mode):
    plan = plan_route("Lake Tahoe")
    assert len(plan.stops) == 3
    assert all(s.name.startswith("Lake Tahoe") for s in plan.stops)


def test_mock_plan_passes_the_planner_checks(mock_mode):
    plan = plan_route("A -> B")
    assert plan.problems() == []
    # The text agent's fields are left empty for the text agent.
    assert plan.description == ""
    assert all(s.narration == "" for s in plan.stops)


def test_mock_more_than_five_places_is_an_error(mock_mode):
    with pytest.raises(PlannerError, match="limited to 5 stops, but this one has 6"):
        plan_route("A -> B -> C -> D -> E -> F")


def test_mock_no_places_is_an_error(mock_mode):
    with pytest.raises(PlannerError, match="Couldn't find any places"):
        plan_route("->")


def test_mock_feedback_shows_up_in_prompts(mock_mode):
    plan = plan_route("A -> B", feedback="more sunsets")
    assert all("more sunsets" in s.video_prompt for s in plan.stops)


# ---------- Real mode (fake model, no internet) ----------

@pytest.fixture
def fake_llm(real_mode, monkeypatch):
    """Real mode, but ask_json returns a canned answer and records the prompt."""
    calls = []

    def install(answer):
        def fake_ask_json(prompt, schema, model):
            MODELS_USED.append(model)
            calls.append(prompt)
            if isinstance(answer, Exception):
                raise answer
            return answer
        monkeypatch.setattr(planner_agent, "ask_json", fake_ask_json)
        return calls

    return install


LLM_PLAN = {"stops": [
    {"name": "Mobile, AL", "attractions": ["USS Alabama"], "video_prompt": "Drone over Mobile Bay."},
    {"name": "Biloxi, MS", "attractions": ["Biloxi Lighthouse"], "video_prompt": "Drone over the lighthouse."},
]}


def test_real_mode_builds_plan_from_llm_answer(fake_llm):
    prompts = fake_llm(LLM_PLAN)

    plan = plan_route("Mobile, AL -> Biloxi, MS")

    assert plan.trip_text == "Mobile, AL -> Biloxi, MS"
    assert [s.name for s in plan.stops] == ["Mobile, AL", "Biloxi, MS"]
    assert plan.stops[1].attractions == ["Biloxi Lighthouse"]
    assert plan.stops[0].video_prompt == "Drone over Mobile Bay."
    assert plan.problems() == []
    assert "Mobile, AL -> Biloxi, MS" in prompts[0]


def test_real_mode_regenerate_sends_feedback_and_previous_plan(fake_llm):
    prompts = fake_llm(LLM_PLAN)
    previous = plan_route("Mobile, AL -> Biloxi, MS")

    plan_route("Mobile, AL -> Biloxi, MS", feedback="show the beach", previous_plan=previous)

    assert "show the beach" in prompts[1]
    assert "Drone over the lighthouse." in prompts[1]  # the old plan, so the model can improve it


def test_real_mode_too_many_stops_is_an_error(fake_llm):
    fake_llm({"stops": [{"name": f"Town {n}", "attractions": [], "video_prompt": "x"} for n in range(6)]})

    with pytest.raises(PlannerError, match="limited to 5 stops"):
        plan_route("a very long road trip")


def test_real_mode_incomplete_answer_is_an_error(fake_llm):
    fake_llm({"stops": [{"attractions": ["no name here"]}]})

    with pytest.raises(PlannerError, match="incomplete"):
        plan_route("Lake Tahoe")


def test_real_mode_llm_failure_becomes_planner_error(fake_llm):
    fake_llm(LLMError("The text model is busy right now"))

    with pytest.raises(PlannerError, match="text model is busy"):
        plan_route("Lake Tahoe")


MODELS_USED = []
REAL_ANSWER = LLM_PLAN


def test_real_mode_uses_its_own_llm_model(fake_llm):
    MODELS_USED.clear()
    fake_llm(REAL_ANSWER)

    plan_route('Lake Tahoe')

    assert MODELS_USED == [config.PLANNER_MODEL]
