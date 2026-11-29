"""
assembly.py - joins the clips and narration into the final files.
This is plain Python + ffmpeg, not an agent: it makes no decisions.

Input:  an approved TripPlan, plus clips/stop_N.mp4 and audio/stop_N.mp3
        in the run folder (made by the video and audio agents)
Output: preview_silent.mp4          the official output: video only, NO audio track
        preview_with_voiceover.mp4  demo version with the narration laid over it
        trip_description.md         the written trip description

How a clip and its narration line up ("scene" = one stop):
  - Every clip is scaled and cropped to 1280x720, so clips of any size join cleanly.
  - A scene lasts VIDEO_CLIP_SECONDS, or longer if its narration is longer.
    When the narration is longer, the clip's last frame is held until the
    narration ends, so no words are ever cut off.

The orchestrator only calls assemble().
"""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import config
from mock_media import run_ffmpeg
from models import TripPlan

WIDTH, HEIGHT, FPS = 1280, 720, 24


class AssemblyError(Exception):
    """A problem the person running the program should see, in plain English."""


def assemble(plan: TripPlan, run_dir: Path) -> dict[str, Path]:
    """Build the three final files and return their paths."""
    clips, audios = _find_inputs(plan, run_dir)
    scene_seconds = [max(config.VIDEO_CLIP_SECONDS, media_seconds(audio)) for audio in audios]

    silent = config.silent_preview_path(run_dir)
    voiceover = config.voiceover_preview_path(run_dir)
    with TemporaryDirectory() as work:
        work = Path(work)
        scenes = [
            _make_scene(clip, length, work / f"scene_{n}.mp4")
            for n, (clip, length) in enumerate(zip(clips, scene_seconds), start=1)
        ]
        _join_scenes(scenes, work / "scenes.txt", silent)
        narration = _make_narration_track(audios, scene_seconds, work / "narration.m4a")
        # Copy the video as-is and add the narration: both are the same length.
        run_ffmpeg(["-i", str(silent), "-i", str(narration),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "copy", str(voiceover)])

    description = config.description_path(run_dir)
    description.write_text(_description_markdown(plan), encoding="utf-8")
    print(f"[assembly] Made {silent.name}, {voiceover.name}, {description.name} "
          f"({sum(scene_seconds):.1f} seconds)")
    return {"silent": silent, "voiceover": voiceover, "description": description}


def media_seconds(path: Path) -> float:
    """How long an audio or video file is, according to ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        raise AssemblyError(f"Couldn't read the length of {path.name}. Is it a real media file?") from None


# ---------- Steps ----------

def _find_inputs(plan: TripPlan, run_dir: Path) -> tuple[list[Path], list[Path]]:
    """Find every stop's clip and mp3, or say exactly which one is missing."""
    if not plan.stops:
        raise AssemblyError("The plan has no stops, so there is nothing to assemble.")
    clips, audios = [], []
    for number, stop in enumerate(plan.stops, start=1):
        clip, audio = config.clip_path(run_dir, number), config.audio_path(run_dir, number)
        if not clip.is_file():
            raise AssemblyError(f"Stop {number} ({stop.name}) has no clip at {clip}. Run the video step again.")
        if not audio.is_file():
            raise AssemblyError(f"Stop {number} ({stop.name}) has no narration at {audio}. Run the audio step again.")
        clips.append(clip)
        audios.append(audio)
    return clips, audios


def _make_scene(clip: Path, seconds: float, out_path: Path) -> Path:
    """
    Turn one clip into a 1280x720, `seconds`-long, silent scene.

    scale+crop fills the frame without stretching; tpad holds the last frame
    (in case the narration is longer than the clip); trim cuts the scene to
    exactly `seconds`.
    """
    run_ffmpeg([
        "-i", str(clip),
        "-vf", (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},"
                f"fps={FPS},setsar=1,tpad=stop_mode=clone:stop_duration={seconds},trim=duration={seconds}"),
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path),
    ])
    return out_path


def _join_scenes(scenes: list[Path], list_file: Path, out_path: Path) -> None:
    """Join the scenes end to end. They share one format, so no re-encoding is needed."""
    list_file.write_text("".join(f"file '{scene}'\n" for scene in scenes), encoding="utf-8")
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", "-an", str(out_path)])


def _make_narration_track(audios: list[Path], scene_seconds: list[float], out_path: Path) -> Path:
    """
    One audio track for the whole video: each narration starts with its
    scene, padded with silence until the next scene begins.
    """
    inputs = [arg for audio in audios for arg in ("-i", str(audio))]
    padded = "".join(
        f"[{n}:a]aresample=44100,apad=whole_dur={length},atrim=duration={length}[a{n}];"
        for n, length in enumerate(scene_seconds)
    )
    joined = "".join(f"[a{n}]" for n in range(len(audios)))
    run_ffmpeg([*inputs, "-filter_complex", f"{padded}{joined}concat=n={len(audios)}:v=0:a=1[out]",
                "-map", "[out]", "-c:a", "aac", str(out_path)])
    return out_path


def _description_markdown(plan: TripPlan) -> str:
    """The written trip description, one section per stop."""
    lines = [f"# Trip: {plan.trip_text}", "", plan.description, ""]
    for number, stop in enumerate(plan.stops, start=1):
        lines += [f"## Stop {number}: {stop.name}", ""]
        if stop.attractions:
            lines += [f"**Attractions:** {', '.join(stop.attractions)}", ""]
        lines += [f"> {stop.narration}", ""]
    return "\n".join(lines)
