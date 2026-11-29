"""
video_agent.py - makes one silent drone-style clip per trip stop.

Provider: the free LTX-Video model on a public Hugging Face app
(config.VIDEO_SPACE). No API key or billing needed.

Input:  an approved TripPlan (every stop has a video_prompt)
Output: clips/stop_N.mp4, one silent clip per stop, in stop order.

The orchestrator only calls make_clips().
"""

import os
from pathlib import Path

import config
from mock_media import make_mock_clip
from models import TripPlan

# Things we never want in a travel clip. The video app avoids whatever is listed here.
NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted, text, watermark"


# ---------- Errors ----------

class VideoAgentError(Exception):
    """A problem the person running the program should see, in plain English."""


# ---------- The function the orchestrator calls ----------

def make_clips(plan: TripPlan, run_dir: Path) -> list[Path]:
    """
    Make one silent clip per stop and return their paths, in stop order.

    Clips that already exist from an earlier run are reused, so a rerun
    never makes (or waits for) the same clip twice.

    Raises VideoAgentError with a readable message if anything goes wrong.
    """
    _check_plan(plan)

    paths = [config.clip_path(run_dir, number) for number in range(1, len(plan.stops) + 1)]
    app = None  # connect only if a clip actually needs making
    for number, (stop, path) in enumerate(zip(plan.stops, paths), start=1):
        if path.exists():
            print(f"[video] Stop {number}: reusing {path.name} (made by an earlier run)")
            continue
        print(f"[video] Stop {number}: making clip for {stop.name}...")
        if not config.MOCK_MODE and app is None:
            app = _video_client()
        _make_one_clip(app, stop.video_prompt, number, path)
    return paths


def _check_plan(plan: TripPlan) -> None:
    """
    Stop before making ANY clip if the plan can't be filmed.

    WHY check every stop first: finding a problem at stop 3 should not
    happen after waiting for (or paying for) stops 1 and 2.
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

def _make_one_clip(app, prompt: str, stop_number: int, path: Path) -> None:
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
            make_mock_clip(partial, stop_number, config.VIDEO_CLIP_SECONDS)
        else:
            _generate_clip(app, prompt, stop_number, partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)  # clean up if anything above failed


def _generate_clip(app, prompt: str, stop_number: int, out_path: Path) -> None:
    """Ask the free video app for one clip and save it at out_path."""
    job = app.submit(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        input_image_filepath=None,
        input_video_filepath=None,
        height_ui=config.VIDEO_HEIGHT,
        width_ui=config.VIDEO_WIDTH,
        mode="text-to-video",
        duration_ui=config.VIDEO_CLIP_SECONDS,
        ui_frames_to_use=9,
        seed_ui=42,
        randomize_seed=True,
        ui_guidance_scale=1,
        improve_texture_flag=True,
        api_name="/text_to_video",
    )
    try:
        video, _seed = job.result(timeout=config.VIDEO_TIMEOUT_SECONDS)
    except TimeoutError:
        job.cancel()
        raise VideoAgentError(
            f"Stop {stop_number}: the free video app took longer than "
            f"{config.VIDEO_TIMEOUT_SECONDS} seconds. It may be busy; try again later "
            "or run with --mock."
        ) from None
    except Exception as error:
        raise VideoAgentError(
            f"Stop {stop_number}: the free video app ({config.VIDEO_SPACE}) failed: {error}. "
            "It may be busy or out of its free daily limit. Try again later, add a free "
            "Hugging Face token to .env as HF_TOKEN, or run with --mock."
        ) from error

    # The app keeps the finished clip on its server; download it into our run folder.
    _download(video["video"]["url"], out_path)


def _download(url: str, out_path: Path) -> None:
    """
    Save the finished clip from the video app.

    WHY not let gradio_client download it: its built-in download sometimes
    gets "403 Forbidden" when a Hugging Face token is set, while a plain
    request for the same file works.
    """
    import httpx  # installed with gradio_client

    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with out_path.open("wb") as file:
                for chunk in response.iter_bytes():
                    file.write(chunk)
    except httpx.HTTPError as error:
        raise VideoAgentError(
            f"The clip was made but couldn't be downloaded ({error}). Try again."
        ) from error


def _video_client():
    """Connect to the free video app once per run."""
    try:
        from gradio_client import Client
    except ImportError as error:
        raise VideoAgentError(
            "The video library is missing. Run: pip install -r requirements.txt"
        ) from error
    try:
        # HF_TOKEN is optional: without it we use the smaller anonymous daily limit.
        return Client(config.VIDEO_SPACE, token=os.environ.get("HF_TOKEN") or None,
                      verbose=False, download_files=False)  # we download clips ourselves
    except Exception as error:
        raise VideoAgentError(
            f"Couldn't connect to the free video app ({config.VIDEO_SPACE}). "
            "Check your internet connection, or run with --mock."
        ) from error
