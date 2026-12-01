"""
video_agent.py - makes one silent drone-style clip per trip stop.

Provider (config.VIDEO_PROVIDER):
  "openrouter" (default): ByteDance Seedance 2.0 Mini (config.VIDEO_MODEL)
                          through OpenRouter's video API, paid from credits.
  "ltx":                  the free LTX-Video app on Hugging Face (config.VIDEO_SPACE).

Input:  an approved TripPlan (every stop has a video_prompt)
Output: clips/stop_N.mp4, one silent clip per stop, in stop order.

The orchestrator only calls make_clips().
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import config
from mock_media import make_mock_clip
from models import TripPlan

PROVIDERS = ("openrouter", "ltx")

# OpenRouter's video API: submit a job, check it every POLL_SECONDS, download the mp4.
OPENROUTER_URL = config.OPENROUTER_URL
POLL_SECONDS = 10
FINISHED = {"completed", "failed", "cancelled", "expired"}

# Things we never want in a travel clip. The LTX app avoids whatever is listed here.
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
    if not config.MOCK_MODE and config.VIDEO_PROVIDER not in PROVIDERS:
        raise VideoAgentError(
            f"VIDEO_PROVIDER is '{config.VIDEO_PROVIDER}'. Set it to one of: {', '.join(PROVIDERS)}."
        )

    paths = [config.clip_path(run_dir, number) for number in range(1, len(plan.stops) + 1)]
    todo = []
    for number, (stop, path) in enumerate(zip(plan.stops, paths), start=1):
        if path.exists():
            print(f"[video] Stop {number}: reusing {path.name} (made by an earlier run)")
        else:
            todo.append((number, stop, path))
    if not todo:
        return paths

    is_ltx = not config.MOCK_MODE and config.VIDEO_PROVIDER == "ltx"
    app = _video_client() if is_ltx else None  # the LTX app connection, only if needed
    # WHY all clips at once: each one takes 1-2 minutes on OpenRouter, so three
    # in parallel finish in about the time of one. The free LTX app has a small
    # queue, so it still gets one clip at a time.
    with ThreadPoolExecutor(max_workers=1 if is_ltx else len(todo)) as pool:
        jobs = []
        for number, stop, path in todo:
            print(f"[video] Stop {number}: making clip for {stop.name}...")
            jobs.append(pool.submit(_make_one_clip, app, stop.video_prompt, number, path))
        for job in jobs:
            job.result()  # re-raises the first error, in stop order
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
        elif config.VIDEO_PROVIDER == "openrouter":
            _openrouter_clip(prompt, stop_number, partial)
        else:
            _generate_clip(app, prompt, stop_number, partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)  # clean up if anything above failed


# ---------- Provider: OpenRouter (default) ----------

def _openrouter_clip(prompt: str, stop_number: int, out_path: Path) -> None:
    """Submit one clip to OpenRouter, wait for it to finish, and download it."""
    label = f"Stop {stop_number}"
    request = {
        "model": config.VIDEO_MODEL,
        "prompt": prompt,
        "duration": config.VIDEO_CLIP_SECONDS,
        "resolution": config.VIDEO_RESOLUTION,
        "aspect_ratio": "16:9",
        "generate_audio": False,  # clips stay silent; the voiceover is made separately
    }
    with _openrouter_http(config.get_api_key("OPENROUTER_API_KEY")) as http:
        job = _openrouter_call(http, "POST", "/videos", label, json=request)
        job_id = job["id"]
        deadline = time.monotonic() + config.VIDEO_TIMEOUT_SECONDS
        while job.get("status") not in FINISHED:
            if time.monotonic() > deadline:
                raise VideoAgentError(
                    f"{label}: the video took longer than {config.VIDEO_TIMEOUT_SECONDS} seconds. "
                    "OpenRouter may still finish (and charge for) it; check openrouter.ai/activity "
                    "before trying again."
                )
            time.sleep(POLL_SECONDS)
            job = _openrouter_call(http, "GET", f"/videos/{job_id}", label)
        if job["status"] != "completed":
            raise VideoAgentError(f"{label}: OpenRouter {job['status']} the video: {job.get('error') or 'no reason given'}.")
        _openrouter_download(http, job_id, label, out_path)


def _openrouter_http(api_key: str):
    """An HTTP client that sends the OpenRouter key with every request."""
    import httpx  # installed with gradio_client

    return httpx.Client(base_url=OPENROUTER_URL, headers={"Authorization": f"Bearer {api_key}"}, timeout=60)


# Plain-English help for OpenRouter's error codes.
OPENROUTER_HELP = {
    401: "The OPENROUTER_API_KEY in .env isn't valid. Copy it again from openrouter.ai/keys.",
    402: "Your OpenRouter credits ran out. Add credits at openrouter.ai/credits.",
    403: "OpenRouter refused the request (spending limit, or the prompt was flagged). Edit the shot and try again.",
    429: "OpenRouter is rate-limiting us. Wait a minute and try again.",
}


def _openrouter_call(http, method: str, path: str, label: str, **kwargs) -> dict:
    """One OpenRouter API call; any error becomes a readable VideoAgentError."""
    import httpx

    try:
        response = http.request(method, path, **kwargs)
    except httpx.HTTPError as error:
        raise VideoAgentError(f"{label}: couldn't reach OpenRouter ({error}). Check your internet connection.") from error
    if response.status_code >= 400:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = response.text[:200]
        help_text = OPENROUTER_HELP.get(response.status_code, "Try again in a minute.")
        raise VideoAgentError(f"{label}: OpenRouter error {response.status_code} ({message}). {help_text}")
    return response.json()


def _openrouter_download(http, job_id: str, label: str, out_path: Path) -> None:
    """Save the finished mp4. Right after finishing, the file can need a few more seconds (409)."""
    for _attempt in range(3):
        response = http.get(f"/videos/{job_id}/content", params={"index": 0}, timeout=120)
        if response.status_code != 409:
            break
        time.sleep(POLL_SECONDS)
    if response.status_code != 200:
        raise VideoAgentError(f"{label}: the video was made but couldn't be downloaded "
                              f"(error {response.status_code}). Try again.")
    out_path.write_bytes(response.content)


# ---------- Provider: free LTX app on Hugging Face ----------

def _generate_clip(app, prompt: str, stop_number: int, out_path: Path) -> None:
    """Ask the free LTX video app for one clip and save it at out_path."""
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
