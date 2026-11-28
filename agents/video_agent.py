"""
video_agent.py - makes one silent drone-style clip per trip stop.

Provider: Google Veo on Vertex AI (real mode is not built yet).

Input:  an approved TripPlan (every stop has a video_prompt)
Output: clips/stop_N.mp4, one silent clip per stop, in stop order.

STATUS: piece 1 of the video agent. Mock mode works.
Real mode (calling Veo) raises NotImplementedError for now.

The orchestrator only calls make_clips().
"""

from pathlib import Path

import config
from mock_media import make_mock_clip
from models import TripPlan


# ---------- Errors ----------

class VideoAgentError(Exception):
    """A problem the person running the program should see, in plain English."""


# ---------- The function the orchestrator calls ----------

def make_clips(plan: TripPlan, run_dir: Path) -> list[Path]:
    """
    Make one silent clip per stop and return their paths, in stop order.

    Clips that already exist from an earlier run are reused, so a rerun
    never pays for the same clip twice.

    Raises VideoAgentError with a readable message if the plan can't be filmed.
    """
    _check_plan(plan)

    paths = [config.clip_path(run_dir, number) for number in range(1, len(plan.stops) + 1)]
    for number, (stop, path) in enumerate(zip(plan.stops, paths), start=1):
        if path.exists():
            print(f"[video] Stop {number}: reusing {path.name} (made by an earlier run)")
            continue
        print(f"[video] Stop {number}: making clip for {stop.name}...")
        _make_one_clip(stop.video_prompt, number, path)
    return paths


def _check_plan(plan: TripPlan) -> None:
    """
    Stop before making ANY clip if the plan can't be filmed.

    WHY check every stop first: in real mode each clip costs money, so
    finding a problem at stop 3 should not happen after paying for stops 1 and 2.
    """
    if not plan.stops:
        raise VideoAgentError("The plan has no stops, so there is nothing to film.")
    for number, stop in enumerate(plan.stops, start=1):
        if not stop.video_prompt.strip():
            raise VideoAgentError(
                f"Stop {number} ({stop.name}) has no video prompt. "
                "Add one in the review step and try again."
            )


# ---------- Making one clip ----------

def _make_one_clip(prompt: str, stop_number: int, path: Path) -> None:
    """
    Make the clip under a temporary ".partial" name, then rename it.

    WHY: if the program crashes halfway, a half-made stop_N.mp4 would look
    finished and be "reused" forever. Renaming only after success means the
    final name always holds a complete clip.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")  # stop_1.partial.mp4
    try:
        if config.MOCK_MODE:
            make_mock_clip(partial, stop_number, config.VEO_CLIP_SECONDS)
        else:
            raise NotImplementedError(
                "The real video agent (calling Veo) isn't built yet. Run with MOCK_MODE=1."
            )
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)  # clean up if anything above failed
