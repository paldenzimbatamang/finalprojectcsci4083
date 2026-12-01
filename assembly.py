"""
assembly.py - joins the clips and narration into the final files.
This is plain Python + ffmpeg, not an agent: it makes no decisions.

Input:  an approved TripPlan, plus clips/stop_N.mp4 and audio/stop_N.mp3
        in the run folder (made by the video and audio agents)
Output: preview_silent.mp4          the official output: video only, NO audio track
        preview_with_voiceover.mp4  the combined video: clips + voiceover + the
                                    narration burned in as captions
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
VOICE_LOUDNESS_LUFS = -16  # usual loudness for online video

# How captions look: white text with a dark outline, near the bottom edge.
CAPTION_STYLE = "FontSize=20,Outline=2,Shadow=0,MarginV=28"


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
        # WHY check first: some ffmpeg builds (e.g. the standard Homebrew one)
        # don't include the "subtitles" filter. Captions are a nice extra, so
        # without the filter we still make the video, just without captions.
        if ffmpeg_has_subtitles_filter():
            (work / "captions.srt").write_text(captions_srt(plan, scene_seconds), encoding="utf-8")
            # Run inside `work` so the filter can use the short name "captions.srt".
            caption_args = ["-vf", f"subtitles=captions.srt:force_style='{CAPTION_STYLE}'"]
        else:
            print("[assembly] Note: this ffmpeg has no 'subtitles' filter, so "
                  f"{voiceover.name} will have no captions.")
            caption_args = []
        # Add the narration track (and burn in the captions, if we can).
        run_ffmpeg(["-i", str(silent), "-i", str(narration), *caption_args,
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "copy", "-movflags", "+faststart", str(voiceover)], cwd=work)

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


def ffmpeg_has_subtitles_filter() -> bool:
    """
    True if this computer's ffmpeg can burn in captions.

    `ffmpeg -filters` prints one line per filter, like
    " .. subtitles  V->V  Render text subtitles ...". The second word is the
    filter's name, so we look for a line whose second word is "subtitles".
    """
    result = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return any(line.split()[1:2] == ["subtitles"] for line in result.stdout.splitlines())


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
    # WHY loudnorm: ElevenLabs voices come out at about -23 LUFS (TV level), which
    # sounds too quiet on laptop speakers. -16 LUFS is the usual level for online video.
    run_ffmpeg([*inputs, "-filter_complex",
                f"{padded}{joined}concat=n={len(audios)}:v=0:a=1,"
                f"loudnorm=I={VOICE_LOUDNESS_LUFS}:TP=-1.5:LRA=11,aresample=44100[out]",
                "-map", "[out]", "-c:a", "aac", str(out_path)])
    return out_path


def captions_srt(plan: TripPlan, scene_seconds: list[float]) -> str:
    """
    Captions in SRT format: each stop's narration stays on screen for its whole scene.

    Curly braces are removed because the caption renderer treats {...} as
    formatting codes, and narration text should never change the styling.
    """
    blocks, start = [], 0.0
    for number, (stop, length) in enumerate(zip(plan.stops, scene_seconds), start=1):
        text = " ".join(stop.narration.replace("{", "").replace("}", "").split())
        blocks.append(f"{number}\n{_srt_time(start)} --> {_srt_time(start + length)}\n{text}\n")
        start += length
    return "\n".join(blocks)


def _srt_time(seconds: float) -> str:
    """12.5 -> '00:00:12,500' (SRT uses a comma before the milliseconds)."""
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def _description_markdown(plan: TripPlan) -> str:
    """The written trip description, one section per stop."""
    lines = [f"# Trip: {plan.trip_text}", "", plan.description, ""]
    for number, stop in enumerate(plan.stops, start=1):
        lines += [f"## Stop {number}: {stop.name}", ""]
        if stop.attractions:
            lines += [f"**Attractions:** {', '.join(stop.attractions)}", ""]
        lines += [f"> {stop.narration}", ""]
    return "\n".join(lines)
