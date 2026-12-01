"""
main.py - the command-line entry point.

Examples:
    python main.py "Mobile, AL -> Biloxi, MS -> New Orleans, LA" --mock
    python main.py "Lake Tahoe"

--mock runs the whole pipeline with no API calls (free, no keys needed).
"""

import argparse
import sys

import config
import orchestrator
from agents.director_agent import DirectorError
from agents.planner_agent import PlannerError
from agents.text_agent import TextAgentError
from agents.video_agent import VideoAgentError
from assembly import AssemblyError

# Errors that already carry a plain-English message for the person running
# the program. RuntimeError/ValueError cover missing keys, missing ffmpeg,
# and the audio agent's messages.
FRIENDLY_ERRORS = (PlannerError, DirectorError, TextAgentError, VideoAgentError,
                   AssemblyError, RuntimeError, ValueError)


def main(argv: list[str] | None = None) -> int:
    """Run one trip and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description="Turn a trip into a drone-style video preview.")
    parser.add_argument("trip", help='e.g. "Lake Tahoe" or "Mobile, AL -> Biloxi, MS"')
    parser.add_argument("--mock", action="store_true", help="no API calls: fake text, clips, and audio")
    args = parser.parse_args(argv)

    if args.mock:
        config.MOCK_MODE = True

    try:
        result = orchestrator.run(args.trip)
    except FRIENDLY_ERRORS as error:
        print(f"\nStopped: {error}")
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped by you.")
        return 1

    if result.outputs:
        print("\nDone! Your files:")
        for path in result.outputs.values():
            print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
