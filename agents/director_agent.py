"""
director_agent.py - the scene director: decides what each clip shows and
writes the final, short video prompt for it.

Provider: Xiaomi MiMo through OpenRouter, model config.DIRECTOR_MODEL, through llm.ask_json().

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
from llm import LLMError, ask_json, per_stop_schema, per_stop_values
from models import TripPlan

# Room for camera, subject, motion, light, and style in one shot, without
# so much detail that the video model loses focus in a short clip.
PROMPT_MAX_WORDS = 70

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
        prompts = _llm_prompts(plan)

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


# ---------- Real mode (DeepSeek) ----------

def _llm_prompts(plan: TripPlan) -> list[str]:
    """Ask the model to direct every scene at once, then check its answer."""
    try:
        answer = ask_json(_director_prompt(plan), per_stop_schema(len(plan.stops)), config.DIRECTOR_MODEL)
    except LLMError as error:
        raise DirectorError(str(error)) from error

    count = len(plan.stops)
    try:
        prompts = per_stop_values(answer, count)
    except (KeyError, TypeError, AttributeError) as error:
        raise DirectorError(
            f"The model should have directed {count} scenes, one per stop. Please try again."
        ) from error
    if not all(prompts):
        raise DirectorError("The model's scene list was incomplete. Please try again.")
    return prompts


def _director_prompt(plan: TripPlan) -> str:
    """Write the director's instructions, listing every scene in trip order."""
    scenes = "\n".join(
        f"{n}. {stop.name} (attractions: {', '.join(stop.attractions) or 'none listed'}). "
        f"Scene idea: {stop.video_prompt}"
        for n, stop in enumerate(plan.stops, start=1)
    )
    return f"""You are an award-winning travel cinematographer directing a short aerial film.
Each scene below becomes ONE silent {config.VIDEO_CLIP_SECONDS}-second clip, played in this order:

{scenes}

Write exactly one video prompt per scene, as stop_1 to stop_{len(plan.stops)}. An AI video model reads each prompt,
so write it as ONE vivid sentence that covers, in this order:
1. Camera: one smooth, continuous drone move with its speed, height, and direction
   (for example "slow, steady drone push-in at low altitude toward ...").
2. Subject: the scene's most iconic REAL landmark or view, described concretely:
   shapes, materials, colors, scale, and what surrounds it.
3. Life: one or two gentle natural movements (waves rolling in, palm fronds swaying,
   clouds drifting, cars gliding over a bridge) so the clip feels alive.
4. Light: the same time of day and light words in every prompt.
   Golden hour works best: warm low sun, long soft shadows, light haze.
5. Look: end with "cinematic, photorealistic, smooth stabilized 4K aerial footage".

Rules for the whole film:
- Use a DIFFERENT camera move for each scene: slow push-in, sweeping orbit, high pull-back
  reveal, low glide over water or road, rising crane over trees or rooftops, lateral tracking.
- Scene 1 opens with a wide establishing shot. The last scene ends with a slow pull-back
  and rise that feels like a goodbye.
- Keep motion gentle and possible in {config.VIDEO_CLIP_SECONDS} seconds: no cuts, no fast spins,
  no sudden zooms, no shaky footage.
- Only describe what is really there. Do not invent buildings or scenery.
- Never show close-up faces, readable text or signs, logos, watermarks, or split screens.
- Present tense, no line breaks or lists inside a prompt, at most {PROMPT_MAX_WORDS} words each.

Example of the quality we want (a different place; never copy it):
"Slow, steady drone glide low over the still turquoise water of Lake Louise toward
snow-capped peaks and Victoria Glacier, pine forest lining both shores, a red canoe drifting
near the shore, mist lifting off the surface, warm golden-hour sunlight with long soft
shadows, cinematic, photorealistic, smooth stabilized 4K aerial footage."
"""
