"""
orchestrator.py - runs every step of the pipeline in order.

This is our own plain-Python orchestration (professor's requirement #2):
ordinary function calls, no agent framework. Agents never call each other;
the orchestrator hands the TripPlan from one to the next.

    trip text
      -> planner   (stops + attractions)          \
      -> director  (one shot prompt per scene)     |  plan_trip()
      -> text      (description + narration)      /
      -> HUMAN REVIEW  approve / edit / regenerate / quit
      -> video     (one silent clip per scene)    \
      -> audio     (one mp3 per scene)             |  produce()
      -> assembly  (final previews + description) /
      -> upload    (the video to Cloudinary, if CLOUDINARY_URL is set)

plan_trip() and produce() are separate so a web page can show its own
review screen between them; run() is the command-line version with the
review step built in.

Every step is timed and written to run_log.csv (step, seconds, result, error).
"""

import csv
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import config
from agents.audio_agent import make_voiceovers
from agents.director_agent import direct_scenes
from agents.planner_agent import plan_route
from agents.text_agent import write_text
from agents.video_agent import make_clips
from assembly import assemble
from cloud_upload import CloudUploadError, upload_video
from human_review import review_plan
from models import TripPlan

LOG_COLUMNS = ["step", "seconds", "result", "error"]
LOG_LOCK = threading.Lock()


@dataclass
class RunResult:
    """What a finished run produced. outputs is empty if the person quit at review."""

    run_dir: Path
    plan: TripPlan
    outputs: dict[str, Path | str] = field(default_factory=dict)  # "cloud_url" is a link, not a Path


# ---------- The two halves of the pipeline ----------

def plan_trip(trip_text: str, run_dir: Path, feedback: str = "",
              previous_plan: TripPlan | None = None) -> TripPlan:
    """Planner -> director -> text. Returns a plan ready for human review."""
    plan = _step(run_dir, "planner", plan_route, trip_text, feedback, previous_plan)
    plan = _step(run_dir, "director", direct_scenes, plan)
    return _step(run_dir, "text", write_text, plan)


def produce(plan: TripPlan, run_dir: Path) -> dict[str, Path | str]:
    """Video + audio (at the same time) -> assembly -> upload, for an APPROVED plan. Returns the final files."""
    # WHY in parallel: they don't depend on each other, and the voiceover is
    # ready long before the clips, so it adds no wait.
    with ThreadPoolExecutor(max_workers=2) as pool:
        video = pool.submit(_step, run_dir, "video", make_clips, plan, run_dir)
        audio = pool.submit(_step, run_dir, "audio", make_voiceovers, plan, run_dir)
        video.result()  # re-raises the step's error, if any
        audio.result()
    outputs = _step(run_dir, "assembly", assemble, plan, run_dir)
    return {**outputs, **_upload(outputs["voiceover"], run_dir)}


def _upload(video: Path, run_dir: Path) -> dict[str, str]:
    """
    Post the video to Cloudinary: {"cloud_url": link}, or {} if skipped or failed.

    WHY a failed upload doesn't stop the run: the video is already made and
    saved locally; only the shareable link is missing. run_log.csv has the error.
    """
    try:
        url = _step(run_dir, "upload", upload_video, video, run_dir.name)
    except CloudUploadError as error:
        print(f"[upload] Skipped: {error}")
        return {}
    if not url:
        return {}
    config.cloud_url_path(run_dir).write_text(url, encoding="utf-8")
    return {"cloud_url": url}


# ---------- The command-line run ----------

def run(trip_text: str, ask=None) -> RunResult:
    """
    The whole pipeline with the human review step in the terminal.

    ask: how the reviewer's answers are read. Normally input(); tests pass
    scripted answers.
    """
    ask = ask or input  # looked up now, not at import time, so tests can replace input()
    run_dir = config.new_run_dir()
    print(f"Run folder: {run_dir}  (mock mode: {config.MOCK_MODE})")
    plan = plan_trip(trip_text, run_dir)

    while True:
        review = review_plan(plan, config.plan_path(run_dir), ask=ask)
        _log(run_dir, "review", 0.0, review.action)
        if review.action == "quit":
            print("Stopped at review. No video or audio was made.")
            return RunResult(run_dir, review.plan)
        if review.action == "approve":
            return RunResult(run_dir, review.plan, produce(review.plan, run_dir))
        # "regenerate": back through the agents with the reviewer's feedback.
        plan = plan_trip(trip_text, run_dir, feedback=review.feedback, previous_plan=review.plan)


# ---------- Timing and the run log ----------

def _step(run_dir: Path, name: str, function, *args):
    """Run one step, timing it and logging success or failure."""
    start = time.monotonic()
    try:
        result = function(*args)
    except Exception as error:
        _log(run_dir, name, time.monotonic() - start, "failed", str(error))
        raise
    _log(run_dir, name, time.monotonic() - start, "ok")
    return result


def _log(run_dir: Path, step: str, seconds: float, result: str, error: str = "") -> None:
    """Add one row to run_log.csv, writing the header the first time."""
    path = config.run_log_path(run_dir)
    with LOG_LOCK, path.open("a", newline="", encoding="utf-8") as file:  # video + audio log from 2 threads
        is_new = file.tell() == 0
        writer = csv.writer(file)
        if is_new:
            writer.writerow(LOG_COLUMNS)
        writer.writerow([step, f"{seconds:.1f}", result, error])
