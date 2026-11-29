"""
Tests for assembly.py: joining clips and narration into the final files.

These use real ffmpeg on cheap mock media (colored clips, beep audio),
so they're free and work offline.

Run with:  pytest tests/test_assembly.py
"""

import json
import subprocess

import pytest

import config
from assembly import AssemblyError, assemble
from mock_media import make_mock_audio, make_mock_clip, run_ffmpeg
from models import Stop, TripPlan

SHORT = "Welcome to Biloxi."  # about 2 seconds of speech, shorter than a clip
LONG = " ".join(["word"] * 20)  # 8 seconds of speech, longer than a 5-second clip


def probe(path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def seconds(path) -> float:
    return float(probe(path)["format"]["duration"])


def make_run(tmp_path, narrations, small_clip=False) -> TripPlan:
    """Build a run folder with one mock clip and one mock mp3 per narration."""
    stops = []
    for number, narration in enumerate(narrations, start=1):
        stops.append(Stop(name=f"Town {number}", attractions=["Pier"], video_prompt="x", narration=narration))
        clip = config.clip_path(tmp_path, number)
        clip.parent.mkdir(parents=True, exist_ok=True)
        if small_clip:  # the size the free video app makes
            run_ffmpeg(["-f", "lavfi", "-i", f"color=c=gray:s=704x512:r=24:d={config.VIDEO_CLIP_SECONDS}",
                        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)])
        else:
            make_mock_clip(clip, number, config.VIDEO_CLIP_SECONDS)
        audio = config.audio_path(tmp_path, number)
        audio.parent.mkdir(parents=True, exist_ok=True)
        make_mock_audio(audio, narration)
    return TripPlan(trip_text="Town 1 -> Town 2", stops=stops, description="A short coastal hop.")


def test_silent_preview_is_720p_with_no_audio_and_one_clip_length_per_stop(tmp_path):
    plan = make_run(tmp_path, [SHORT, SHORT], small_clip=True)

    outputs = assemble(plan, tmp_path)

    info = probe(outputs["silent"])
    assert [s["codec_type"] for s in info["streams"]] == ["video"]  # professor's rule #5
    assert (info["streams"][0]["width"], info["streams"][0]["height"]) == (1280, 720)
    assert seconds(outputs["silent"]) == pytest.approx(2 * config.VIDEO_CLIP_SECONDS, abs=0.3)


def test_voiceover_preview_has_audio_and_matches_video_length(tmp_path):
    plan = make_run(tmp_path, [SHORT, SHORT])

    outputs = assemble(plan, tmp_path)

    info = probe(outputs["voiceover"])
    assert sorted(s["codec_type"] for s in info["streams"]) == ["audio", "video"]
    assert seconds(outputs["voiceover"]) == pytest.approx(seconds(outputs["silent"]), abs=0.3)


def test_long_narration_holds_the_clip_so_nothing_is_cut_off(tmp_path):
    plan = make_run(tmp_path, [LONG, SHORT])
    narration_seconds = seconds(config.audio_path(tmp_path, 1))

    outputs = assemble(plan, tmp_path)

    expected = narration_seconds + config.VIDEO_CLIP_SECONDS
    assert seconds(outputs["silent"]) == pytest.approx(expected, abs=0.3)
    assert seconds(outputs["voiceover"]) == pytest.approx(expected, abs=0.3)


def test_writes_trip_description_with_every_stop(tmp_path):
    plan = make_run(tmp_path, [SHORT, LONG])

    outputs = assemble(plan, tmp_path)

    text = outputs["description"].read_text(encoding="utf-8")
    assert "A short coastal hop." in text
    assert "Town 1" in text and "Town 2" in text
    assert SHORT in text


def test_missing_clip_is_a_clear_error(tmp_path):
    plan = make_run(tmp_path, [SHORT, SHORT])
    config.clip_path(tmp_path, 2).unlink()

    with pytest.raises(AssemblyError, match="Stop 2 .*clip"):
        assemble(plan, tmp_path)
