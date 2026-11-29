"""
Tests for agents/director_agent.py, the scene director.

None of these call the real model API (real-mode tests use a fake),
so they're free and work offline.

Run with:  pytest tests/test_director_agent.py
"""

import pytest

import config
from agents import director_agent
from agents.director_agent import PROMPT_MAX_WORDS, DirectorError, direct_scenes
from llm import LLMError
from models import Stop, TripPlan


def three_stop_plan() -> TripPlan:
    return TripPlan(
        trip_text="Mobile, AL -> Biloxi, MS -> New Orleans, LA",
        stops=[
            Stop(name="Mobile, AL", attractions=["USS Alabama"], video_prompt="The battleship in the bay."),
            Stop(name="Biloxi, MS", attractions=["Biloxi Lighthouse"], video_prompt="The white lighthouse."),
            Stop(name="New Orleans, LA", attractions=["French Quarter"], video_prompt="The French Quarter rooftops."),
        ],
    )


@pytest.fixture
def mock_mode(monkeypatch):
    monkeypatch.setattr(config, "MOCK_MODE", True)


@pytest.fixture
def fake_llm(monkeypatch):
    """Real mode, but ask_json returns a canned answer and records the prompt."""
    monkeypatch.setattr(config, "MOCK_MODE", False)
    prompts = []

    def install(answer):
        def fake_ask_json(prompt, schema, model):
            MODELS_USED.append(model)
            prompts.append(prompt)
            if isinstance(answer, Exception):
                raise answer
            return answer
        monkeypatch.setattr(director_agent, "ask_json", fake_ask_json)
        return prompts

    return install


# ---------- Mock mode ----------

def test_mock_gives_every_scene_a_different_camera_move(mock_mode):
    original = three_stop_plan()

    plan = direct_scenes(original)

    prompts = [s.video_prompt for s in plan.stops]
    assert len(set(p.split(":")[0] for p in prompts)) == 3  # three different moves
    assert "The white lighthouse." in prompts[1]  # keeps the planner's scene idea
    assert original.stops[1].video_prompt == "The white lighthouse."  # input plan not changed


# ---------- Real mode (fake model) ----------

def test_real_mode_directs_all_scenes_in_one_request(fake_llm):
    prompts = fake_llm({
        "stop_1": "Slow push-in toward the USS Alabama at golden hour.",
        "stop_2": "Orbit around the Biloxi Lighthouse at golden hour.",
        "stop_3": "High pull-back over French Quarter rooftops at golden hour.",
    })

    plan = direct_scenes(three_stop_plan())

    assert [s.video_prompt for s in plan.stops] == [
        "Slow push-in toward the USS Alabama at golden hour.",
        "Orbit around the Biloxi Lighthouse at golden hour.",
        "High pull-back over French Quarter rooftops at golden hour.",
    ]
    assert [s.name for s in plan.stops] == ["Mobile, AL", "Biloxi, MS", "New Orleans, LA"]
    request = prompts[0]
    assert "The white lighthouse." in request and "French Quarter" in request
    assert f"{config.VIDEO_CLIP_SECONDS}-second" in request


def test_real_mode_trims_overlong_prompts(fake_llm):
    long_prompt = " ".join(["word"] * (PROMPT_MAX_WORDS + 20))
    fake_llm({f"stop_{n}": long_prompt for n in (1, 2, 3)})

    plan = direct_scenes(three_stop_plan())

    assert all(len(s.video_prompt.split()) == PROMPT_MAX_WORDS for s in plan.stops)


def test_real_mode_wrong_number_of_scenes_is_an_error(fake_llm):
    fake_llm({"stop_1": "Only one scene."})

    with pytest.raises(DirectorError, match="3 scenes"):
        direct_scenes(three_stop_plan())


def test_real_mode_llm_failure_becomes_director_error(fake_llm):
    fake_llm(LLMError("The text model is busy right now"))

    with pytest.raises(DirectorError, match="text model is busy"):
        direct_scenes(three_stop_plan())


def test_plan_with_no_stops_is_rejected(mock_mode):
    with pytest.raises(DirectorError, match="no stops"):
        direct_scenes(TripPlan(trip_text="nowhere"))


MODELS_USED = []
REAL_ANSWER = {"stop_1": "Push-in.", "stop_2": "Orbit.", "stop_3": "Pull-back."}


def test_real_mode_uses_its_own_llm_model(fake_llm):
    MODELS_USED.clear()
    fake_llm(REAL_ANSWER)

    direct_scenes(three_stop_plan())

    assert MODELS_USED == [config.DIRECTOR_MODEL]
