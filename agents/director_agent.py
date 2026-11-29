"""
director_agent.py - the scene director: decides what each clip shows and
writes the final, short video prompt for it.

Provider: Google Gemini (free tier), through llm.ask_json().

Input:  a TripPlan from the planner (each stop has a one-line scene idea
        in video_prompt)
Output: a NEW TripPlan where each video_prompt is a ready-to-film shot.

WHY a separate agent: the planner looks at one stop at a time and only
says WHAT is there. The director looks at ALL scenes together, like a film
director, and decides HOW to film them: a different camera move per scene,
the same light across the whole trip so the clips feel like one video, and
one continuous move that fits a single short clip.

The orchestrator only calls direct_scenes().
"""

from dataclasses import replace

import config
from llm import LLMError, ask_json
from models import TripPlan

# Short prompts work best for the free video model and keep scenes focused.
PROMPT_MAX_WORDS = 45

# Mock mode cycles through these, so you can see every scene gets its own move.
CAMERA_MOVES = ["Slow push-in", "Sweeping orbit", "High pull-back reveal", "Low glide", "Rising crane"]


# ---------- Errors ----------

class DirectorError(Exception):
    """A problem the person running the program should see, in plain English."""


# ---------- The function the orchestrator calls ----------

def direct_scenes(plan: TripPlan) -> TripPlan:
    """
    Return a copy of the plan with a final shot prompt for every stop.

    The plan passed in is not changed.
    Raises DirectorError with a readable message if anything goes wrong.
    """
    if not plan.stops:
        raise DirectorError("The plan has no stops, so there are no scenes to direct.")

    if config.MOCK_MODE:
        prompts = _mock_prompts(plan)
    else:
        prompts = _gemini_prompts(plan)

    stops = [replace(stop, video_prompt=_trim(prompt)) for stop, prompt in zip(plan.stops, prompts)]
    return replace(plan, stops=stops)


def _trim(prompt: str) -> str:
    """Keep at most PROMPT_MAX_WORDS words, so no prompt runs too long for one clip."""
    return " ".join(prompt.split()[:PROMPT_MAX_WORDS])


# ---------- Mock mode ----------

def _mock_prompts(plan: TripPlan) -> list[str]:
    """Fake shot prompts with no API call: a different camera move per scene."""
    return [
        f"[MOCK] {CAMERA_MOVES[(n - 1) % len(CAMERA_MOVES)]}: {stop.video_prompt}"
        for n, stop in enumerate(plan.stops, start=1)
    ]


# ---------- Real mode (Gemini) ----------

SCENES_SCHEMA = {
    "type": "object",
    "properties": {
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"video_prompt": {"type": "string"}},
                "required": ["video_prompt"],
            },
        },
    },
    "required": ["scenes"],
}


def _gemini_prompts(plan: TripPlan) -> list[str]:
    """Ask Gemini to direct every scene at once, then check its answer."""
    try:
        answer = ask_json(_director_prompt(plan), SCENES_SCHEMA)
    except LLMError as error:
        raise DirectorError(str(error)) from error

    try:
        prompts = [scene["video_prompt"].strip() for scene in answer["scenes"]]
    except (KeyError, TypeError, AttributeError) as error:
        raise DirectorError("Gemini's scene list was incomplete. Please try again.") from error
    if len(prompts) != len(plan.stops) or not all(prompts):
        raise DirectorError(
            f"Gemini should have directed {len(plan.stops)} scenes but gave {len(prompts)}. "
            "Please try again."
        )
    return prompts


def _director_prompt(plan: TripPlan) -> str:
    """Write the director's instructions, listing every scene in trip order."""
    scenes = "\n".join(
        f"{n}. {stop.name} (attractions: {', '.join(stop.attractions) or 'none listed'}). "
        f"Scene idea: {stop.video_prompt}"
        for n, stop in enumerate(plan.stops, start=1)
    )
    return f"""You are the director of a short drone-style travel video.
Each scene below becomes ONE silent {config.VIDEO_CLIP_SECONDS}-second clip, in this order:

{scenes}

Write one video prompt per scene, in the same order. Rules:
- One continuous drone camera move per clip, no cuts. Use a DIFFERENT move for each scene
  (for example: slow push-in, orbit, pull-back reveal, low glide, rising crane).
- Open the trip with a wide establishing shot; end it with a pull-back that feels like a goodbye.
- Use the same time of day and light in every scene, so the clips feel like one video.
- Show the scene's best landmark or view. Describe it concretely (shapes, colors, light).
- No people's faces, no text, no logos.
- At most {PROMPT_MAX_WORDS} words per prompt.
"""
