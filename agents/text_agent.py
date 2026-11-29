"""
text_agent.py - writes the trip description and a short narration for each stop.

Provider: Alibaba Qwen through OpenRouter, model config.TEXT_MODEL, through llm.ask_json().

Input:  a TripPlan from the planner and scene director (stops have names
        and shot prompts, but no narration yet)
Output: a NEW TripPlan with plan.description filled in, and
        stop.narration filled in on every stop.

The orchestrator only calls write_text().
"""

from dataclasses import replace

import config
from llm import LLMError, ask_json, per_stop_schema, per_stop_values
from models import TripPlan


# ---------- Errors ----------

class TextAgentError(Exception):
    """A problem the person running the program should see, in plain English."""


# ---------- The function the orchestrator calls ----------

def write_text(plan: TripPlan) -> TripPlan:
    """
    Return a copy of the plan with the trip description and one narration per stop.

    The plan passed in is not changed.
    Raises TextAgentError with a readable message if anything goes wrong.
    """
    # WHY check first: with no stops there is nothing to describe, and this
    # check stops us from making a useless model call.
    if not plan.stops:
        raise TextAgentError("The plan has no stops, so there is nothing to describe.")

    if config.MOCK_MODE:
        description, narrations = _mock_text(plan)
    else:
        description, narrations = _llm_text(plan)

    stops = [replace(stop, narration=_trim(text)) for stop, text in zip(plan.stops, narrations)]
    return replace(plan, stops=stops, description=description)


def _trim(narration: str) -> str:
    """
    Keep at most NARRATION_MAX_WORDS words.

    WHY: each clip is config.VIDEO_CLIP_SECONDS long, and people speak about
    2.5 words per second. A longer narration would outlast its clip.
    """
    return " ".join(narration.split()[: config.NARRATION_MAX_WORDS])


# ---------- Mock mode ----------

def _mock_text(plan: TripPlan) -> tuple[str, list[str]]:
    """Write fake text with no API call (free, works without an API key)."""
    narrations = [
        f"Stop {number}: welcome to {stop.name}."
        for number, stop in enumerate(plan.stops, start=1)
    ]
    names = ", ".join(stop.name for stop in plan.stops)
    return f"[MOCK] This trip visits {len(plan.stops)} stops: {names}.", narrations


# ---------- Real mode (DeepSeek) ----------

def _text_schema(count: int) -> dict:
    """The answer's shape: a description plus exactly one narration per stop."""
    return {
        "type": "object",
        "properties": {"description": {"type": "string"}, "narrations": per_stop_schema(count)},
        "required": ["description", "narrations"],
    }


def _llm_text(plan: TripPlan) -> tuple[str, list[str]]:
    """Ask the model for the description and narrations, then check its answer."""
    try:
        answer = ask_json(_text_prompt(plan), _text_schema(len(plan.stops)), config.TEXT_MODEL)
    except LLMError as error:
        raise TextAgentError(str(error)) from error

    count = len(plan.stops)
    try:
        description = answer["description"].strip()
        narrations = per_stop_values(answer["narrations"], count)
    except (KeyError, TypeError, AttributeError) as error:
        raise TextAgentError(
            f"The model should have written {count} narrations, one per stop. Please try again."
        ) from error
    if not all(narrations) or not description:
        raise TextAgentError("The model's text was incomplete. Please try again.")
    return description, narrations


def _text_prompt(plan: TripPlan) -> str:
    """Write the instructions for the model, listing every stop in trip order."""
    stops = "\n".join(
        f"{n}. {stop.name} (attractions: {', '.join(stop.attractions) or 'none listed'}). "
        f"On screen: {stop.video_prompt}"
        for n, stop in enumerate(plan.stops, start=1)
    )
    return f"""You write the voiceover for a short drone-style travel video.
Trip: {plan.trip_text}
Each stop below is one {config.VIDEO_CLIP_SECONDS}-second clip, in this order:

{stops}

Write:
- description: a warm 2-4 sentence description of the whole trip, for a written handout.
- narrations: exactly one line per stop, as stop_1 to stop_{len(plan.stops)}, spoken over that
  stop's clip. One line covers the whole stop, not each attraction.
  Each narration is at most {config.NARRATION_MAX_WORDS} words, so it fits the clip.
  Name the place, match what is on screen, and make the lines flow as one story.
"""
