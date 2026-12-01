"""
Tests for assembly.py: joining clips and narration into the final files.

These use real ffmpeg on cheap mock media (colored clips, silent audio),
so they're free and work offline.

Run with:  pytest tests/test_assembly.py
"""

import json
import subprocess

import pytest

import assembly
import config
from assembly import AssemblyError, assemble, captions_srt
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


def frame_bytes(path, at_seconds: float) -> bytes:
    """One raw video frame, to compare what two videos show at the same moment."""
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(at_seconds), "-i", str(path), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout


def white_pixels(frame: bytes) -> int:
    """Count near-white pixels. Mock clips are plain colors; captions are white text."""
    return sum(1 for i in range(0, len(frame), 3) if min(frame[i:i + 3]) > 230)


def test_combined_video_shows_narration_captions_but_silent_preview_does_not(tmp_path):
    plan = make_run(tmp_path, [SHORT, SHORT])

    outputs = assemble(plan, tmp_path)

    assert white_pixels(frame_bytes(outputs["voiceover"], 1)) > 500  # caption text is there
    assert white_pixels(frame_bytes(outputs["silent"], 1)) == 0  # official preview stays clean


def test_without_subtitles_filter_combined_video_is_made_without_captions(tmp_path, monkeypatch, capsys):
    # Pretend this computer's ffmpeg has no "subtitles" filter, like the standard Homebrew build.
    monkeypatch.setattr(assembly, "ffmpeg_has_subtitles_filter", lambda: False)
    plan = make_run(tmp_path, [SHORT, SHORT])

    outputs = assemble(plan, tmp_path)

    info = probe(outputs["voiceover"])
    assert sorted(s["codec_type"] for s in info["streams"]) == ["audio", "video"]  # still made, with voice
    assert white_pixels(frame_bytes(outputs["voiceover"], 1)) == 0  # but no caption text
    assert "no 'subtitles' filter" in capsys.readouterr().out  # and the user is told why


def test_captions_follow_each_scene_and_drop_formatting_codes():
    plan = TripPlan(trip_text="x", stops=[
        Stop(name="A", narration="Welcome to {\\b1}Mobile."),
        Stop(name="B", narration="Biloxi shines."),
    ])

    srt = captions_srt(plan, [5.0, 6.5])

    assert srt == (
        "1\n00:00:00,000 --> 00:00:05,000\nWelcome to \\b1Mobile.\n\n"
        "2\n00:00:05,000 --> 00:00:11,500\nBiloxi shines.\n"
    )
