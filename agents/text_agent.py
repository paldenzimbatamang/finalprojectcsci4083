"""
text_agent.py - writes the trip description and a short narration for each stop.

Provider: Google Gemini (free tier), through llm.ask_json().

Input:  a TripPlan from the planner and scene director (stops have names
        and shot prompts, but no narration yet)
Output: a NEW TripPlan with plan.description filled in, and
        stop.narration filled in on every stop.

The orchestrator only calls write_text().
"""

from dataclasses import replace

import config
from llm import LLMError, ask_json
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
    # check stops us from making a useless Gemini call.
    if not plan.stops:
        raise TextAgentError("The plan has no stops, so there is nothing to describe.")

    if config.MOCK_MODE:
        description, narrations = _mock_text(plan)
    else:
        description, narrations = _gemini_text(plan)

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
        f"Stop {number}: welcome to {stop.name}, a great place to explore."
        for number, stop in enumerate(plan.stops, start=1)
    ]
    names = ", ".join(stop.name for stop in plan.stops)
    return f"[MOCK] This trip visits {len(plan.stops)} stops: {names}.", narrations


# ---------- Real mode (Gemini) ----------

TEXT_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "narrations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["description", "narrations"],
}


def _gemini_text(plan: TripPlan) -> tuple[str, list[str]]:
    """Ask Gemini for the description and narrations, then check its answer."""
    try:
        answer = ask_json(_text_prompt(plan), TEXT_SCHEMA)
    except LLMError as error:
        raise TextAgentError(str(error)) from error

    try:
        description = answer["description"].strip()
        narrations = [text.strip() for text in answer["narrations"]]
    except (KeyError, TypeError, AttributeError) as error:
        raise TextAgentError("Gemini's text was incomplete. Please try again.") from error
    if len(narrations) != len(plan.stops) or not all(narrations) or not description:
        raise TextAgentError(
            f"Gemini should have written {len(plan.stops)} narrations but gave {len(narrations)}. "
            "Please try again."
        )
    return description, narrations


def _text_prompt(plan: TripPlan) -> str:
    """Write the instructions for Gemini, listing every stop in trip order."""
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
- narrations: one line per stop, in the same order, spoken over that stop's clip.
  Each narration is at most {config.NARRATION_MAX_WORDS} words, so it fits the clip.
  Name the place, match what is on screen, and make the lines flow as one story.
"""
