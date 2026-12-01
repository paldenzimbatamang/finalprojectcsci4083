"""
planner_agent.py - turns the user's trip text into a list of stops.

Provider: DeepSeek through OpenRouter, model config.PLANNER_MODEL, through llm.ask_json().

Input:  "Mobile, AL -> Biloxi, MS -> New Orleans, LA"
Output: a TripPlan whose stops each have a name, attractions, and a
        one-line scene idea in video_prompt. The scene director turns that
        idea into the final shot prompt. Narration and description are left
        empty for the text agent.

The orchestrator only calls plan_route().
"""

import json

import config
from llm import LLMError, ask_json
from models import MAX_STOPS, Stop, TripPlan

# ---------- Settings ----------

# Trip text longer than this is almost certainly a mistake (or a pasted essay).
MAX_TRIP_TEXT_CHARS = 500

# Team decision: a single destination like "Lake Tahoe" becomes 3 stops.
SINGLE_DESTINATION_SPOTS = 3


# ---------- Errors ----------

class PlannerError(Exception):
    """A problem the person running the program should see, in plain English."""


# ---------- The function the orchestrator calls ----------

def plan_route(trip_text: str, feedback: str = "", previous_plan: TripPlan | None = None) -> TripPlan:
    """
    Turn trip text into a TripPlan with stops filled in.

    feedback and previous_plan are only used when the human reviewer chooses
    "regenerate", so the new plan can fix what the reviewer didn't like.

    Raises PlannerError with a readable message if anything goes wrong.
    """
    trip_text = trip_text.strip()

    # Check the input before doing any work (and, later, before spending money).
    if not trip_text:
        raise PlannerError('Please type a trip, e.g. "Lake Tahoe" or "Mobile, AL -> Biloxi, MS".')
    if len(trip_text) > MAX_TRIP_TEXT_CHARS:
        raise PlannerError(f"The trip text is too long ({len(trip_text)} characters; the limit is {MAX_TRIP_TEXT_CHARS}).")

    if config.MOCK_MODE:
        plan = _mock_plan(trip_text, feedback)
        _check_stop_count(plan)
        return plan

    plan = _llm_plan(trip_text, feedback, previous_plan)
    _check_stop_count(plan)
    return plan


# ---------- Real mode (DeepSeek) ----------

# The exact shape we ask the model for, so we can read its answer reliably.
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "stops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "attractions": {"type": "array", "items": {"type": "string"}},
                    "video_prompt": {"type": "string"},
                },
                "required": ["name", "attractions", "video_prompt"],
            },
        },
    },
    "required": ["stops"],
}


def _llm_plan(trip_text: str, feedback: str, previous_plan: TripPlan | None) -> TripPlan:
    """Ask the model for the stops, then check its answer before trusting it."""
    try:
        answer = ask_json(_planner_prompt(trip_text, feedback, previous_plan), PLAN_SCHEMA, config.PLANNER_MODEL)
    except LLMError as error:
        raise PlannerError(str(error)) from error

    try:
        stops = [
            Stop(
                name=item["name"].strip(),
                attractions=[a.strip() for a in item["attractions"] if a.strip()],
                video_prompt=item["video_prompt"].strip(),
            )
            for item in answer["stops"]
        ]
    except (KeyError, TypeError, AttributeError) as error:
        raise PlannerError("The model's plan was incomplete. Please try again.") from error
    if any(not stop.name or not stop.video_prompt for stop in stops):
        raise PlannerError("The model's plan was incomplete. Please try again.")
    return TripPlan(trip_text=trip_text, stops=stops)


def _planner_prompt(trip_text: str, feedback: str, previous_plan: TripPlan | None) -> str:
    """Write the instructions for the model. Rules match what mock mode does."""
    prompt = f"""You plan short drone-video previews of road trips.

The traveler typed this trip (between the lines):
---
{trip_text}
---

Rules:
- If the trip lists places separated by "->", use exactly those places, in that order, one stop each.
- If it names a single destination, pick its {SINGLE_DESTINATION_SPOTS} most scenic spots as the stops.
- Never more than {MAX_STOPS} stops.
- For each stop give: the place name, 1 to 3 real attractions there, and video_prompt:
  ONE short sentence saying what a drone camera should show (a landmark or view). No people's faces, no text.
"""
    if feedback and previous_plan is not None:
        previous = json.dumps([{"name": s.name, "video_prompt": s.video_prompt} for s in previous_plan.stops])
        prompt += f"""
A reviewer rejected this earlier plan:
{previous}
Their feedback: {feedback}
Make a new plan that fixes what they asked for.
"""
    elif feedback:
        prompt += f"\nReviewer feedback to follow: {feedback}\n"
    return prompt


# ---------- Mock mode ----------

def _mock_plan(trip_text: str, feedback: str) -> TripPlan:
    """
    Build a fake plan with no API call (free, works without an API key).

    "A -> B -> C" gives 3 stops in order, and a single destination gives
    3 spots, the same rule the real planner will follow. Feedback is added
    to each prompt so you can SEE that "regenerate" really changed the plan.
    """
    names = [part.strip() for part in trip_text.split("->") if part.strip()]
    if len(names) == 1:
        names = [f"{names[0]} (spot {n})" for n in range(1, SINGLE_DESTINATION_SPOTS + 1)]

    stops = []
    for name in names:
        prompt = f"[MOCK] Slow aerial drone shot over {name} on a clear afternoon."
        if feedback:
            prompt += f" (Reviewer feedback: {feedback})"
        stops.append(Stop(
            name=name,
            attractions=[f"Mock attraction 1 near {name}", f"Mock attraction 2 near {name}"],
            video_prompt=prompt,
        ))
    return TripPlan(trip_text=trip_text, stops=stops)


def _check_stop_count(plan: TripPlan) -> None:
    """
    Stop with a clear message if the plan has no stops or too many.

    These are problems with the TRIP TEXT, so the person needs to change
    what they typed.
    """
    if not plan.stops:
        raise PlannerError(
            "Couldn't find any places in your trip. "
            'Try something like "Lake Tahoe" or "Mobile, AL -> Biloxi, MS".'
        )
    if len(plan.stops) > MAX_STOPS:
        raise PlannerError(
            f"Trips are limited to {MAX_STOPS} stops, but this one has {len(plan.stops)}. "
            "Please shorten the trip and try again."
        )
