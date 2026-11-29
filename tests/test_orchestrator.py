"""
Tests for orchestrator.py and main.py: the whole pipeline, end to end.

Everything runs in mock mode (no API calls, free, offline). The human
review step gets scripted answers instead of someone typing.

Run with:  pytest tests/test_orchestrator.py
"""

import csv
import json
import subprocess

import pytest

import config
import main
import orchestrator
from agents.video_agent import VideoAgentError

TRIP = "Mobile, AL -> Biloxi, MS -> New Orleans, LA"


@pytest.fixture
def mock_run(monkeypatch, tmp_path):
    """Mock mode, with every run folder created inside tmp_path."""
    monkeypatch.setattr(config, "MOCK_MODE", True)
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "output")


def answers(*replies):
    """A fake input() that gives these replies in order."""
    queue = list(replies)
    return lambda prompt="": queue.pop(0)


def log_rows(run_dir) -> list[dict]:
    with config.run_log_path(run_dir).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def audio_streams(path) -> int:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                             "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return sum(s["codec_type"] == "audio" for s in json.loads(result.stdout)["streams"])


def test_approved_trip_makes_all_final_files_and_logs_every_step(mock_run):
    result = orchestrator.run(TRIP, ask=answers("a"))

    assert result.outputs["silent"].is_file()
    assert audio_streams(result.outputs["silent"]) == 0
    assert audio_streams(result.outputs["voiceover"]) == 1
    assert "Biloxi, MS" in result.outputs["description"].read_text(encoding="utf-8")
    steps = [(row["step"], row["result"]) for row in log_rows(result.run_dir)]
    assert steps == [("planner", "ok"), ("director", "ok"), ("text", "ok"), ("review", "approve"),
                     ("video", "ok"), ("audio", "ok"), ("assembly", "ok")]


def test_regenerate_sends_feedback_back_through_the_agents(mock_run):
    result = orchestrator.run(TRIP, ask=answers("r", "more sunsets", "a"))

    approved = json.loads(config.plan_path(result.run_dir).read_text(encoding="utf-8"))
    assert all("more sunsets" in stop["video_prompt"] for stop in approved["stops"])
    assert [row["step"] for row in log_rows(result.run_dir)].count("planner") == 2


def test_quit_at_review_makes_no_clips(mock_run):
    result = orchestrator.run(TRIP, ask=answers("q"))

    assert result.outputs == {}
    assert not any((result.run_dir / "clips").iterdir())
    assert log_rows(result.run_dir)[-1]["result"] == "quit"


def test_failed_step_is_logged_with_its_error(mock_run, monkeypatch):
    def broken_video(plan, run_dir):
        raise VideoAgentError("the free video app is down")

    monkeypatch.setattr(orchestrator, "make_clips", broken_video)

    with pytest.raises(VideoAgentError):
        orchestrator.run(TRIP, ask=answers("a"))

    run_dir = next((config.OUTPUT_DIR).iterdir())
    last = log_rows(run_dir)[-1]
    assert (last["step"], last["result"]) == ("video", "failed")
    assert "the free video app is down" in last["error"]


def test_main_mock_run_succeeds(mock_run, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", answers("a"))

    exit_code = main.main([TRIP, "--mock"])

    assert exit_code == 0
    assert "preview_silent.mp4" in capsys.readouterr().out


def test_main_shows_friendly_error_instead_of_traceback(mock_run, monkeypatch, capsys):
    exit_code = main.main(["   ", "--mock"])

    assert exit_code == 1
    assert "Please type a trip" in capsys.readouterr().out
