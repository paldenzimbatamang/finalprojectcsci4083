"""
web.py - a simple web page for the whole pipeline (same agents as main.py).

Run:  python web.py --mock      then open http://127.0.0.1:5000
      python web.py             real mode (uses the keys in .env)

Pages:
  /                         type a trip, and see the latest videos made here
  /videos                   every video made here
  /runs/<id>/review         HUMAN REVIEW: edit, approve, regenerate, or quit
  /runs/<id>                a progress bar while video + audio are made, then the video

It calls the same orchestrator functions as the command line:
plan_trip() before review, produce() after approval. Production runs in a
background thread so the page can show progress.

Safety: run locally, the server only listens on 127.0.0.1 (your own computer).
Online (Railway sets PORT), every page needs SITE_PASSWORD, and with no password
set every page is refused. It only serves the three final files by name, and
refuses form posts from other websites.
"""

import argparse
import hmac
import os
import re
import shutil
import sys
import threading
from dataclasses import replace
from datetime import datetime
from urllib.parse import urlparse

from flask import Flask, Response, abort, redirect, render_template, request, send_from_directory, url_for

import config
import orchestrator
from main import FRIENDLY_ERRORS
from models import Stop, TripPlan

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # forms are small; refuse anything huge

MAX_FIELD_CHARS = 1000  # longest text we accept in one form box

# ponytail: run state lives in memory, so restarting the server forgets old
# runs (their files stay in output/). Save it to disk if that ever matters.
RUNS: dict[str, dict] = {}

# Only one video is made at a time: it keeps the free video app's daily
# limit predictable, and a double-click can never start a second, paid run.
PRODUCTION_LOCK = threading.Lock()

SERVED_FILES = {"preview_silent.mp4", "preview_with_voiceover.mp4", "trip_description.md"}

RUN_ID = re.compile(r"\d{4}-\d{2}-\d{2}_\d{6}")  # folder names made by config.new_run_dir()
HOME_GALLERY_SIZE = 6  # the home page shows the newest few; /videos shows all

# Sample videos made with the real agents, committed so a fresh server (a new
# Railway deploy) has something in its gallery before anyone makes a video.
DEMO_RUNS_DIR = config.PROJECT_ROOT / "demo_runs"


def copy_demo_runs() -> None:
    """
    Copy each run folder in demo_runs/ into output/, unless output/ already
    has it (so a restart never overwrites anything). Works with a Railway
    volume on output/ too: the first start copies them onto the volume.
    """
    if not DEMO_RUNS_DIR.is_dir():
        return
    for demo in sorted(DEMO_RUNS_DIR.iterdir()):
        target = config.OUTPUT_DIR / demo.name
        if not RUN_ID.fullmatch(demo.name) or target.exists():
            continue
        try:
            shutil.copytree(demo, target)
        except OSError as error:  # the site still works without the samples
            print(f"[web] Couldn't copy the demo run {demo.name} into output/: {error}")


copy_demo_runs()


# ---------- Safety checks ----------

@app.before_request
def require_site_password():
    """
    Online, ask for SITE_PASSWORD on every page, so strangers can't spend the
    OpenRouter and ElevenLabs credits. The browser shows its own login box;
    any username works, only the password is checked.

    Railway sets PORT, so PORT means "this site is on the internet". Online
    with no password set, refuse every page instead of running open.
    """
    password = os.environ.get("SITE_PASSWORD", "")
    if not password:
        if os.environ.get("PORT"):
            abort(503, "Set SITE_PASSWORD in Railway's Variables before putting this site online.")
        return None  # your own computer: no password needed
    given = (request.authorization.password if request.authorization else None) or ""
    # compare_digest takes the same time for every wrong guess, so timing can't leak the password.
    # ponytail: no lockout after wrong guesses, so use a long password; add rate limiting if the link goes public.
    if not hmac.compare_digest(given.encode(), password.encode()):
        return Response("Password needed.", 401, {"WWW-Authenticate": 'Basic realm="Travel preview"'})
    return None


@app.before_request
def refuse_other_websites():
    """
    Block form posts that come from another website (cross-site request
    forgery): a page elsewhere could otherwise make your browser start a run
    that spends your ElevenLabs credits.
    """
    origin = request.headers.get("Origin")
    if request.method == "POST" and origin and urlparse(origin).netloc != request.host:
        abort(403)


def run_dir_for(run_id: str):
    """
    The run's folder, or 404. Runs from before a server restart count too, as
    long as the name looks like a run folder (so "../" can never get in) and
    its plan is on disk.
    """
    run_dir = config.OUTPUT_DIR / run_id
    if run_id not in RUNS and not (RUN_ID.fullmatch(run_id) and config.plan_path(run_dir).is_file()):
        abort(404)
    return run_dir


def run_state(run_id: str) -> dict:
    """This server's record of the run, or one rebuilt from its folder after a restart."""
    run_dir = run_dir_for(run_id)
    if run_id in RUNS:
        return RUNS[run_id]
    is_done = config.voiceover_preview_path(run_dir).is_file()
    return {"trip": "", "status": "done" if is_done else "quit", "error": ""}


def cloud_url(run_dir) -> str | None:
    """The video's Cloudinary link, if it was uploaded."""
    path = config.cloud_url_path(run_dir)
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def rendered_videos() -> list[dict]:
    """
    Every finished video in output/, newest first (run folder names sort by time).

    ponytail: reads each plan.json on every page load; fine for a class demo's
    few dozen runs. Keep an index file if it ever gets slow.
    """
    if not config.OUTPUT_DIR.is_dir():
        return []
    videos = []
    for run_dir in sorted(config.OUTPUT_DIR.iterdir(), reverse=True):
        run_id = run_dir.name
        is_making = RUNS.get(run_id, {}).get("status") == "producing"  # file may be half-written
        if is_making or not RUN_ID.fullmatch(run_id) or not config.voiceover_preview_path(run_dir).is_file():
            continue
        try:
            plan = TripPlan.load(config.plan_path(run_dir))
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"[web] Skipping {run_id} in the gallery: its plan.json can't be read ({error})")
            continue
        link = cloud_url(run_dir)
        videos.append({
            "run_id": run_id,
            "trip": plan.trip_text,
            "stops": len(plan.stops),
            "made": _short_date(run_id),
            "src": link or url_for("files", run_id=run_id, name="preview_with_voiceover.mp4"),
            # Cloudinary makes a still frame when you ask for the .jpg of a video.
            "poster": link.rsplit(".", 1)[0] + ".jpg" if link else None,
        })
    return videos


def _short_date(run_id: str) -> str:
    """2026-11-28_194743 -> "Nov 28" (works on every OS, unlike strftime's %-d)."""
    made = datetime.strptime(run_id, "%Y-%m-%d_%H%M%S")
    return f"{made:%b} {made.day}"


def home_page(**extra):
    videos = rendered_videos()
    return render_template("index.html", mock=config.MOCK_MODE, videos=videos[:HOME_GALLERY_SIZE],
                           has_more=len(videos) > HOME_GALLERY_SIZE, **extra)


def load_plan(run_id: str) -> TripPlan:
    return TripPlan.load(config.plan_path(run_dir_for(run_id)))


# ---------- Pages ----------

@app.get("/")
def home():
    return home_page()


@app.get("/videos")
def videos():
    return render_template("videos.html", mock=config.MOCK_MODE, videos=rendered_videos())


@app.post("/plan")
def plan():
    trip = request.form.get("trip", "")[:MAX_FIELD_CHARS]
    try:
        run_dir = config.new_run_dir()
        trip_plan = orchestrator.plan_trip(trip, run_dir)
    except FileExistsError:
        return home_page(trip=trip, error="Two trips started in the same second. Please try again.")
    except FRIENDLY_ERRORS as error:
        return home_page(trip=trip, error=str(error))

    trip_plan.save(config.plan_path(run_dir))
    RUNS[run_dir.name] = {"trip": trip, "status": "review", "error": ""}
    return redirect(url_for("review", run_id=run_dir.name))


@app.route("/runs/<run_id>/review", methods=["GET", "POST"])
def review(run_id):
    run_dir = run_dir_for(run_id)
    if run_state(run_id)["status"] != "review":
        return redirect(url_for("run_page", run_id=run_id))
    trip_plan = load_plan(run_id)
    if request.method == "GET":
        return render_template("review.html", run_id=run_id, plan=trip_plan, mock=config.MOCK_MODE)

    edited = plan_from_form(trip_plan)
    edited.save(config.plan_path(run_dir))  # keep the reviewer's edits whatever they chose
    action = request.form.get("action")

    if action == "quit":
        RUNS[run_id]["status"] = "quit"
        return redirect(url_for("run_page", run_id=run_id))

    if action == "regenerate":
        feedback = request.form.get("feedback", "").strip()[:MAX_FIELD_CHARS]
        try:
            new_plan = orchestrator.plan_trip(RUNS[run_id]["trip"], run_dir, feedback, edited)
        except FRIENDLY_ERRORS as error:
            return render_template("review.html", run_id=run_id, plan=edited, mock=config.MOCK_MODE,
                                   problems=[str(error)])
        new_plan.save(config.plan_path(run_dir))
        return redirect(url_for("review", run_id=run_id))

    # "approve": the same check the command-line review uses.
    problems = edited.problems(need_text=True)
    if problems:
        return render_template("review.html", run_id=run_id, plan=edited, mock=config.MOCK_MODE,
                               problems=problems)
    if not PRODUCTION_LOCK.acquire(blocking=False):
        return render_template("review.html", run_id=run_id, plan=edited, mock=config.MOCK_MODE,
                               problems=["Another video is being made. Wait for it to finish, then approve."])
    RUNS[run_id]["status"] = "producing"
    if app.testing:
        produce_in_background(run_id, edited)  # tests: finish before the request returns
    else:
        threading.Thread(target=produce_in_background, args=(run_id, edited), daemon=True).start()
    return redirect(url_for("run_page", run_id=run_id))


@app.get("/runs/<run_id>")
def run_page(run_id):
    plan = load_plan(run_id)  # also gives 404 for unknown runs
    return render_template("run.html", run_id=run_id, run=run_state(run_id), plan=plan,
                           cloud_url=cloud_url(config.OUTPUT_DIR / run_id), mock=config.MOCK_MODE)


@app.get("/runs/<run_id>/files/<path:name>")
def files(run_id, name):
    """Serve only the final files, nothing else in the run folder."""
    run_dir = run_dir_for(run_id)
    if name not in SERVED_FILES:
        abort(404)
    return send_from_directory(run_dir, name)


# ---------- Helpers ----------

def plan_from_form(saved: TripPlan) -> TripPlan:
    """
    Build the reviewer's edited plan from the form boxes.

    The number of stops comes from the saved plan, never from the form, so
    a changed form can't add stops beyond the limit.
    """
    def field(name: str) -> str:
        return request.form.get(name, "").strip()[:MAX_FIELD_CHARS]

    stops = [
        Stop(
            name=field(f"stop{n}_name"),
            attractions=[a.strip() for a in field(f"stop{n}_attractions").split(",") if a.strip()],
            video_prompt=field(f"stop{n}_video_prompt"),
            narration=field(f"stop{n}_narration"),
        )
        for n in range(1, len(saved.stops) + 1)
    ]
    return replace(saved, stops=stops, description=field("description"))


def produce_in_background(run_id: str, approved: TripPlan) -> None:
    """Make video + audio + final files, recording success or the error for the page."""
    try:
        orchestrator.produce(approved, config.OUTPUT_DIR / run_id)
        RUNS[run_id]["status"] = "done"
    except Exception as error:  # shown on the page; run_log.csv also has it
        RUNS[run_id].update(status="failed", error=str(error))
    finally:
        PRODUCTION_LOCK.release()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Web page for the travel preview pipeline.")
    parser.add_argument("--mock", action="store_true", help="no API calls: fake text, clips, and audio")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args(argv)
    if args.mock:
        config.MOCK_MODE = True
    # 127.0.0.1 = only this computer can open the page.
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main(sys.argv[1:])
