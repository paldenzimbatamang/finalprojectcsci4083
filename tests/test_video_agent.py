"""
Tests for agents/video_agent.py: mock mode and real mode.

None of these call the real video app: real-mode tests use a fake client,
so they're free and work offline. They do need ffmpeg, because mock clips
are real (plain-colored) mp4 files.

Run with:  pytest tests/test_video_agent.py
"""

import json
import subprocess
import threading

import httpx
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
    """Real mode with the free LTX app, but every call goes to a FakeVideoApp."""
    monkeypatch.setattr(config, "MOCK_MODE", False)
    monkeypatch.setattr(config, "VIDEO_PROVIDER", "ltx")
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


# ---------- Real mode: free LTX app (fake app, no internet) ----------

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


# ---------- Real mode: OpenRouter (fake server, no internet, no cost) ----------

class FakeOpenRouter:
    """
    Plays OpenRouter's video API: submit a job, poll it, download the mp4.

    Each job keeps its own state behind a lock, because the video agent
    submits all clips at the same time from different threads.
    """

    def __init__(self, polls_before_done=1, final_status="completed", submit_status=202):
        self.polls_before_done = polls_before_done
        self.final_status = final_status
        self.submit_status = submit_status
        self.submitted = []
        self.jobs = {}  # job id -> {"prompt": ..., "polls": ...}
        self.auth_headers = set()
        self.lock = threading.Lock()

    def handle(self, request: httpx.Request) -> httpx.Response:
        with self.lock:
            return self._answer(request)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.auth_headers.add(request.headers.get("Authorization"))
        if request.method == "POST" and request.url.path == "/api/v1/videos":
            if self.submit_status != 202:
                return httpx.Response(self.submit_status, json={"error": {"code": self.submit_status,
                                                                          "message": "Insufficient credits"}})
            body = json.loads(request.content)
            self.submitted.append(body)
            job_id = f"job{len(self.submitted)}"
            self.jobs[job_id] = {"prompt": body["prompt"], "polls": self.polls_before_done}
            return httpx.Response(202, json={"id": job_id, "status": "pending",
                                             "polling_url": f"/api/v1/videos/{job_id}"})
        if request.url.path.endswith("/content"):
            job = self.jobs[request.url.path.split("/")[-2]]
            return httpx.Response(200, content=f"mp4 of {job['prompt']}".encode())
        job = self.jobs[request.url.path.split("/")[-1]]
        if job["polls"] > 0:
            job["polls"] -= 1
            return httpx.Response(200, json={"status": "in_progress"})
        return httpx.Response(200, json={"status": self.final_status, "error": "flagged by moderation"
                                         if self.final_status == "failed" else None})


@pytest.fixture
def openrouter(monkeypatch):
    """Real mode with OpenRouter, answered by FakeOpenRouter instead of the internet."""
    monkeypatch.setattr(config, "MOCK_MODE", False)
    monkeypatch.setattr(config, "VIDEO_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(video_agent.time, "sleep", lambda seconds: None)
    server = FakeOpenRouter()
    monkeypatch.setattr(video_agent, "_openrouter_http", lambda key: httpx.Client(
        base_url=video_agent.OPENROUTER_URL, headers={"Authorization": f"Bearer {key}"},
        transport=httpx.MockTransport(server.handle)))
    return server


def test_openrouter_submits_each_scene_polls_and_downloads(openrouter, tmp_path):
    paths = make_clips(two_stop_plan(), tmp_path)

    assert [p.read_bytes() for p in paths] == [  # each clip lands on its own stop
        b"mp4 of Aerial drone shot over Mobile Bay.",
        b"mp4 of Aerial drone shot over Biloxi beach.",
    ]
    body = next(b for b in openrouter.submitted if b["prompt"] == "Aerial drone shot over Mobile Bay.")
    assert body == {
        "model": config.VIDEO_MODEL,
        "prompt": "Aerial drone shot over Mobile Bay.",
        "duration": config.VIDEO_CLIP_SECONDS,
        "resolution": config.VIDEO_RESOLUTION,
        "aspect_ratio": "16:9",
        "generate_audio": False,  # clips stay silent; the voiceover is made separately
    }
    assert openrouter.auth_headers == {"Bearer test-key"}


def test_openrouter_failed_job_gives_its_reason_and_no_file(openrouter, tmp_path):
    openrouter.final_status = "failed"

    with pytest.raises(VideoAgentError, match="Stop 1: .*flagged by moderation"):
        make_clips(two_stop_plan(), tmp_path)

    assert list((tmp_path / "clips").iterdir()) == []


def test_openrouter_out_of_credits_says_so(openrouter, tmp_path):
    openrouter.submit_status = 402

    with pytest.raises(VideoAgentError, match="OpenRouter credits"):
        make_clips(two_stop_plan(), tmp_path)


def test_openrouter_gives_up_after_timeout(openrouter, tmp_path, monkeypatch):
    openrouter.polls_before_done = 10_000
    monkeypatch.setattr(config, "VIDEO_TIMEOUT_SECONDS", 0)

    with pytest.raises(VideoAgentError, match="took longer than"):
        make_clips(two_stop_plan(), tmp_path)


def test_openrouter_missing_key_is_a_clear_error(openrouter, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        make_clips(two_stop_plan(), tmp_path)


def test_openrouter_clips_are_made_at_the_same_time(monkeypatch, tmp_path):
    """Both clips must be in progress together; one-at-a-time would time out the barrier."""
    monkeypatch.setattr(config, "MOCK_MODE", False)
    monkeypatch.setattr(config, "VIDEO_PROVIDER", "openrouter")
    both_started = threading.Barrier(2, timeout=5)

    def fake_clip(prompt, stop_number, out_path):
        both_started.wait()  # raises BrokenBarrierError if the other clip never starts
        out_path.write_bytes(b"clip")

    monkeypatch.setattr(video_agent, "_openrouter_clip", fake_clip)

    paths = make_clips(two_stop_plan(), tmp_path)

    assert [p.read_bytes() for p in paths] == [b"clip", b"clip"]
