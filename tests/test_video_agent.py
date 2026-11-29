"""
Tests for agents/video_agent.py: mock mode and real mode.

None of these call the real video app: real-mode tests use a fake client,
so they're free and work offline. They do need ffmpeg, because mock clips
are real (plain-colored) mp4 files.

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


class FakeJob:
    """Stands in for a gradio_client Job: hands back a video file, or fails."""

    def __init__(self, video_file, error=None):
        self.video_file = video_file
        self.error = error
        self.timeout = None
        self.cancelled = False

    def result(self, timeout=None):
        self.timeout = timeout
        if self.error:
            raise self.error
        url = f"https://video.app/gradio_api/file={self.video_file.name}"
        return {"video": {"path": "/tmp/gradio/x.mp4", "url": url}, "subtitles": None}, 42

    def cancel(self):
        self.cancelled = True


class FakeVideoApp:
    """Stands in for gradio_client.Client and records every request."""

    def __init__(self, video_file, error=None):
        self.video_file = video_file
        self.error = error
        self.requests = []
        self.jobs = []

    def submit(self, **kwargs):
        self.requests.append(kwargs)
        job = FakeJob(self.video_file, self.error)
        self.jobs.append(job)
        return job


@pytest.fixture
def fake_app(monkeypatch, tmp_path):
    """Real mode, but every call goes to a FakeVideoApp instead of the internet."""
    monkeypatch.setattr(config, "MOCK_MODE", False)
    video_file = tmp_path / "from_app.mp4"
    video_file.write_bytes(b"pretend this is an mp4")
    app = FakeVideoApp(video_file)
    connections = []

    def connect():
        connections.append(1)
        return app

    def download(url, out_path):
        app.downloads.append(url)
        out_path.write_bytes(video_file.read_bytes())

    monkeypatch.setattr(video_agent, "_video_client", connect)
    monkeypatch.setattr(video_agent, "_download", download)
    app.connections = connections
    app.downloads = []
    return app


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
        assert float(info["format"]["duration"]) == pytest.approx(config.VIDEO_CLIP_SECONDS, abs=0.5)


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


# ---------- Real mode (fake video app, no internet) ----------

def test_real_mode_asks_video_app_for_each_prompt_and_saves_clips(fake_app, tmp_path):
    run_dir = tmp_path / "run"

    paths = make_clips(two_stop_plan(), run_dir)

    assert [p.read_bytes() for p in paths] == [b"pretend this is an mp4"] * 2
    assert [r["prompt"] for r in fake_app.requests] == [
        "Aerial drone shot over Mobile Bay.",
        "Aerial drone shot over Biloxi beach.",
    ]
    request = fake_app.requests[0]
    assert request["mode"] == "text-to-video"
    assert request["api_name"] == "/text_to_video"
    assert request["duration_ui"] == config.VIDEO_CLIP_SECONDS
    assert (request["width_ui"], request["height_ui"]) == (config.VIDEO_WIDTH, config.VIDEO_HEIGHT)
    assert fake_app.jobs[0].timeout == config.VIDEO_TIMEOUT_SECONDS
    assert len(fake_app.connections) == 1  # one connection reused for every stop
    assert fake_app.downloads == ["https://video.app/gradio_api/file=from_app.mp4"] * 2


def test_real_mode_failure_gives_clear_error_and_no_file(fake_app, tmp_path):
    fake_app.error = RuntimeError("ZeroGPU quota exceeded")
    run_dir = tmp_path / "run"

    with pytest.raises(VideoAgentError, match="Stop 1: the free video app"):
        make_clips(two_stop_plan(), run_dir)

    assert list((run_dir / "clips").iterdir()) == []


def test_real_mode_gives_up_after_timeout_and_cancels_job(fake_app, tmp_path):
    fake_app.error = TimeoutError()

    with pytest.raises(VideoAgentError, match="took longer than"):
        make_clips(two_stop_plan(), tmp_path / "run")

    assert fake_app.jobs[0].cancelled
