"""
Tests for agents/video_agent.py, piece 1: mock mode.

None of these call the real Veo API, so they're free and work offline.
They do need ffmpeg, because mock clips are real (plain-colored) mp4 files.

Run with:  pytest tests/test_video_agent.py
"""

import json
import subprocess

import pytest

import config
from agents import video_agent
from agents.video_agent import VideoAgentError, make_clips
from models import Stop, TripPlan


# ---------- Shared setup ----------

@pytest.fixture
def mock_mode(monkeypatch):
    """Turn mock mode on for one test (monkeypatch undoes it afterwards)."""
    monkeypatch.setattr(config, "MOCK_MODE", True)


def two_stop_plan() -> TripPlan:
    return TripPlan(
        trip_text="Mobile, AL -> Biloxi, MS",
        stops=[
            Stop(name="Mobile, AL", video_prompt="Aerial drone shot over Mobile Bay."),
            Stop(name="Biloxi, MS", video_prompt="Aerial drone shot over Biloxi beach."),
        ],
    )


def probe(path) -> dict:
    """Ask ffprobe for a file's streams and length."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


# ---------- Mock mode ----------

def test_makes_one_silent_720p_clip_per_stop_in_order(mock_mode, tmp_path):
    paths = make_clips(two_stop_plan(), tmp_path)

    assert paths == [config.clip_path(tmp_path, 1), config.clip_path(tmp_path, 2)]
    for path in paths:
        info = probe(path)
        streams = info["streams"]
        assert [s["codec_type"] for s in streams] == ["video"]  # no audio track
        assert (streams[0]["width"], streams[0]["height"]) == (1280, 720)
        assert float(info["format"]["duration"]) == pytest.approx(config.VEO_CLIP_SECONDS, abs=0.5)


def test_reuses_existing_clip_instead_of_making_it_again(mock_mode, tmp_path):
    existing = config.clip_path(tmp_path, 1)
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"made by an earlier run")

    paths = make_clips(two_stop_plan(), tmp_path)

    assert existing.read_bytes() == b"made by an earlier run"
    assert paths[1].is_file()


def test_failed_clip_leaves_no_partial_or_final_file(mock_mode, tmp_path, monkeypatch):
    def broken_mock_clip(out_path, stop_number, seconds):
        out_path.write_bytes(b"half a video")
        raise RuntimeError("ffmpeg crashed")

    monkeypatch.setattr(video_agent, "make_mock_clip", broken_mock_clip)

    with pytest.raises(RuntimeError, match="ffmpeg crashed"):
        make_clips(two_stop_plan(), tmp_path)

    assert list((tmp_path / "clips").iterdir()) == []


def test_missing_video_prompt_is_caught_before_any_clip_is_made(mock_mode, tmp_path):
    plan = two_stop_plan()
    plan.stops[1].video_prompt = "   "

    with pytest.raises(VideoAgentError, match="Stop 2 .*Biloxi, MS.* has no video prompt"):
        make_clips(plan, tmp_path)

    assert not (tmp_path / "clips").exists()


def test_plan_with_no_stops_is_rejected(mock_mode, tmp_path):
    with pytest.raises(VideoAgentError, match="no stops"):
        make_clips(TripPlan(trip_text="nowhere"), tmp_path)
