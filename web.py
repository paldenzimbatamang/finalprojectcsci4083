"""
web.py - a simple web page for the whole pipeline (same agents as main.py).

Run:  python web.py --mock      then open http://127.0.0.1:5000
      python web.py             real mode (uses the keys in .env)

Pages:
  /                         type a trip
  /runs/<id>/review         HUMAN REVIEW: edit, approve, regenerate, or quit
  /runs/<id>                progress while video + audio are made, then the results

It calls the same orchestrator functions as the command line:
plan_trip() before review, produce() after approval. Production runs in a
background thread so the page can show progress.

Safety: the server only listens on 127.0.0.1 (your own computer), only
serves the final files by name, and refuses form posts from other websites.
"""

import argparse
import csv
import sys
import threading
from dataclasses import replace
from urllib.parse import urlparse

from flask import Flask, abort, redirect, render_template, request, send_from_directory, url_for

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


# ---------- Safety checks ----------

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
    """The run's folder, or 404 if this server didn't create that run."""
    if run_id not in RUNS:
        abort(404)
    return config.OUTPUT_DIR / run_id


def load_plan(run_id: str) -> TripPlan:
    return TripPlan.load(config.plan_path(run_dir_for(run_id)))


# ---------- Pages ----------

@app.get("/")
def home():
    return render_template("index.html", mock=config.MOCK_MODE)


@app.post("/plan")
def plan():
    trip = request.form.get("trip", "")[:MAX_FIELD_CHARS]
    try:
        run_dir = config.new_run_dir()
        trip_plan = orchestrator.plan_trip(trip, run_dir)
    except FileExistsError:
        return render_template("index.html", mock=config.MOCK_MODE, trip=trip,
                               error="Two trips started in the same second. Please try again.")
    except FRIENDLY_ERRORS as error:
        return render_template("index.html", mock=config.MOCK_MODE, trip=trip, error=str(error))

    trip_plan.save(config.plan_path(run_dir))
    RUNS[run_dir.name] = {"trip": trip, "status": "review", "error": ""}
    return redirect(url_for("review", run_id=run_dir.name))


@app.route("/runs/<run_id>/review", methods=["GET", "POST"])
def review(run_id):
    run_dir = run_dir_for(run_id)
    if RUNS[run_id]["status"] != "review":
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
    run_dir = run_dir_for(run_id)
    return render_template("run.html", run_id=run_id, run=RUNS[run_id], plan=load_plan(run_id),
                           steps=read_log(run_dir), mock=config.MOCK_MODE)


@app.get("/runs/<run_id>/files/<path:name>")
def files(run_id, name):
    """Serve only the final files and the per-stop mp3s, nothing else in the folder."""
    run_dir = run_dir_for(run_id)
    if name in SERVED_FILES:
        return send_from_directory(run_dir, name)
    stop_numbers = {f"audio/stop_{n}.mp3" for n in range(1, len(load_plan(run_id).stops) + 1)}
    if name in stop_numbers:
        return send_from_directory(run_dir / "audio", name.split("/")[1])
    abort(404)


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


def read_log(run_dir) -> list[dict]:
    """The run_log.csv rows, for the progress list."""
    path = config.run_log_path(run_dir)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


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
