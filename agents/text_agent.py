"""
text_agent.py - writes the trip description and a short narration for each stop.

Provider: Anthropic Claude (model set by CLAUDE_MODEL in .env).

Input:  a TripPlan from the planner (stops have names, attractions and
        video prompts, but no narration yet)
Output: the same TripPlan with plan.description filled in, and
        stop.narration filled in on every stop.

The orchestrator only calls write_text(). Everything else in this file is a
helper for it.
"""

import json

import anthropic

import config
from models import TripPlan

# ---------- Settings ----------

# Effort controls how much Claude thinks before answering. Writing a short
# description and a few one-line narrations is simple, so "low" is enough
# and keeps the cost down.
TEXT_EFFORT = "low"

# Room for Claude's answer. The real answer is a few hundred tokens; the
# extra space means it is never cut off halfway.
MAX_TOKENS = 16000


# ---------- The instructions we send to Claude ----------
# WHY a system prompt: these rules are the same for every trip, so they go in
# the "system" field. Only the trip itself goes in the user message.

SYSTEM_PROMPT = f"""You write the text for a tool that makes silent drone-style video previews of trips.

You get a trip plan: a list of stops, each with its attractions.

Write two things:
1. description: a short written description of the whole trip, 3 to 5 sentences, friendly and specific.
2. narrations: one voiceover line per stop, in the SAME order as the stops.
   - Each line is spoken over an 8-second video clip of that stop, so keep it to {config.NARRATION_MAX_WORDS} words or fewer.
   - Mention the stop by name and one thing that makes it special.
   - Write for the ear: simple words, no lists, no emojis, no hashtags.
   - Only state facts that are really true about the place.

Return exactly one narration for every stop. Do not add or skip any."""


# The exact shape Claude's answer must have. "Structured outputs" makes the
# API enforce this, so we get valid JSON back instead of hoping for it.
TEXT_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "narrations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["description", "narrations"],
    "additionalProperties": False,
}


# ---------- Errors ----------

class TextAgentError(Exception):
    """A problem the person running the program should see, in plain English."""


class _BadReply(Exception):
    """Claude's answer couldn't be used. Used inside this file to trigger one retry."""


# ---------- The function the orchestrator calls ----------

def write_text(plan: TripPlan) -> TripPlan:
    """
    Fill in the trip description and one narration per stop.

    Raises TextAgentError with a readable message if anything goes wrong.
    """
    # WHY check first: with no stops there is nothing to describe, and this
    # check stops us from paying for a useless Claude call.
    if not plan.stops:
        raise TextAgentError("The plan has no stops, so there is nothing to describe.")

    if config.MOCK_MODE:
        return _mock_text(plan)

    return _text_with_claude(plan)


# ---------- Mock mode ----------

def _mock_text(plan: TripPlan) -> TripPlan:
    """
    Write fake text with no API call (free, works without an API key).
    """
    for number, stop in enumerate(plan.stops, start=1):
        narration = f"Stop {number}: welcome to {stop.name}, a great place to explore."

        # WHY cut it short: each clip is about 8 seconds, and about 20 words
        # fits in 8 seconds of speech. The real agent follows the same rule.
        words = narration.split()
        stop.narration = " ".join(words[: config.NARRATION_MAX_WORDS])

    names = ", ".join(stop.name for stop in plan.stops)
    plan.description = f"[MOCK] This trip visits {len(plan.stops)} stops: {names}."
    return plan


# ---------- Real mode ----------

def _text_with_claude(plan: TripPlan) -> TripPlan:
    """
    Ask Claude for the text, check it, and retry ONCE if the answer was unusable.

    WHY only one retry: if Claude gets it wrong twice in a row, a third try
    probably won't help, and each try costs money.
    """
    # max_retries=3: the SDK automatically retries network errors, rate limits
    # (429) and server errors (5xx), waiting a bit longer each time.
    client = anthropic.Anthropic(api_key=config.get_api_key("ANTHROPIC_API_KEY"), max_retries=3)
    user_message = _build_user_message(plan)

    message = user_message
    problems: list[str] = []
    for _attempt in range(2):  # first try + one retry
        try:
            data = _ask_claude(client, message)
            description, narrations = _read_reply(data, len(plan.stops))
        except _BadReply as reason:
            problems = [str(reason)]
        else:
            # Only change the plan once we know the whole answer is good.
            plan.description = description
            for stop, narration in zip(plan.stops, narrations):
                stop.narration = narration
            return plan

        # Retry with the original request plus what was wrong.
        message = user_message + "\n\nYour previous answer had this problem. Fix it:\n- " + "\n- ".join(problems)

    raise TextAgentError("Claude's text still had problems after a retry:\n" + "\n".join(f"- {p}" for p in problems))


def _build_user_message(plan: TripPlan) -> str:
    """The user message: the trip and its stops, numbered so the order is clear."""
    stops = [
        {"stop_number": number, "name": stop.name, "attractions": stop.attractions}
        for number, stop in enumerate(plan.stops, start=1)
    ]
    return (
        f"Trip: {plan.trip_text}\n\n"
        f"Stops ({len(stops)} in total):\n"
        + json.dumps(stops, indent=2, ensure_ascii=False)
    )


def _ask_claude(client: anthropic.Anthropic, message: str) -> dict:
    """
    Send one request to Claude and return its answer as a dict.

    Raises TextAgentError for problems a retry can't fix (bad key, refusal...),
    and _BadReply when the answer arrived but couldn't be read (worth one retry).
    """
    # Catch the most specific errors first, so each gets its own fix-it message.
    try:
        response = client.messages.create(
            model=config.CLAUDE_MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": message}],
            output_config={
                "effort": TEXT_EFFORT,
                "format": {"type": "json_schema", "schema": TEXT_SCHEMA},
            },
        )
    except anthropic.AuthenticationError:
        raise TextAgentError("Claude rejected the API key. Check ANTHROPIC_API_KEY in .env.") from None
    except anthropic.NotFoundError:
        raise TextAgentError(f"Claude model '{config.CLAUDE_MODEL}' was not found. Check CLAUDE_MODEL in .env.") from None
    except anthropic.BadRequestError as error:
        raise TextAgentError(f"Claude rejected the request: {error.message}") from None
    except anthropic.RateLimitError:
        raise TextAgentError("Claude is rate-limiting us, even after retrying. Wait a minute and try again.") from None
    except anthropic.APIStatusError as error:
        raise TextAgentError(f"Claude's servers returned an error ({error.status_code}). Try again later.") from None
    except anthropic.APIConnectionError:
        raise TextAgentError("Couldn't reach Claude. Check your internet connection and try again.") from None

    # stop_reason says WHY Claude stopped writing. Check it before reading the answer.
    if response.stop_reason == "refusal":
        raise TextAgentError("Claude declined to write text for this trip.")
    if response.stop_reason == "max_tokens":
        raise TextAgentError("Claude's answer was cut off because it was too long.")

    # The answer can contain several "blocks", so look for the text block by type.
    text = next((block.text for block in response.content if block.type == "text"), None)
    if text is None:
        raise _BadReply("The answer contained no text.")

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise _BadReply("The answer was not valid JSON.") from None
    if not isinstance(data, dict):
        raise _BadReply("The answer was not a JSON object.")
    return data


def _read_reply(data: dict, stop_count: int) -> tuple[str, list[str]]:
    """
    Check Claude's answer and return (description, narrations).

    Kept separate from the API call so tests can feed it fake answers for free.
    Raises _BadReply with a plain-English reason if anything is wrong.
    """
    description = data.get("description")
    narrations = data.get("narrations")

    if not isinstance(description, str) or not description.strip():
        raise _BadReply("The trip description was missing.")
    if not isinstance(narrations, list) or not all(isinstance(n, str) for n in narrations):
        raise _BadReply("The narrations were not a list of sentences.")
    if len(narrations) != stop_count:
        raise _BadReply(f"There are {stop_count} stops but {len(narrations)} narrations. Write exactly one per stop.")

    for number, narration in enumerate(narrations, start=1):
        if not narration.strip():
            raise _BadReply(f"The narration for stop {number} was empty.")
        word_count = len(narration.split())
        if word_count > config.NARRATION_MAX_WORDS:
            raise _BadReply(
                f"The narration for stop {number} has {word_count} words; "
                f"the limit is {config.NARRATION_MAX_WORDS}."
            )

    return description.strip(), [n.strip() for n in narrations]
