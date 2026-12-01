"""
config.py - settings shared by every part of the pipeline.

It does four jobs:
  1. Reads API keys from the .env file (which is never committed to git).
  2. Holds the MOCK_MODE switch, so we can test without paying for API calls.
  3. Creates a fresh output folder for each run.
  4. Decides the file names for clips and audio, so the video agent, the
     audio agent and assembly all agree on where files live.

IMPORTANT for teammates: read settings as `config.MOCK_MODE`, NOT
`from config import MOCK_MODE`. The second form copies the value once at
import time, so if main.py turns mock mode on later, your file won't see it.
"""

import os
from datetime import datetime
from pathlib import Path

# The folder this file lives in = the project root. Using this instead of
# the "current directory" means paths work no matter where you run python from.
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output"
ENV_FILE = PROJECT_ROOT / ".env"


# ---------- 1. Reading the .env file ----------

def load_env_file(path: Path = ENV_FILE) -> None:
    """
    Read KEY=value lines from .env into environment variables.

    WHY we wrote this ourselves instead of installing python-dotenv: it's
    about 10 lines, and CLAUDE.md asks us to avoid unnecessary libraries.

    Rules: blank lines and lines starting with # are skipped. Quotes around
    a value are removed. A variable that's already set in your terminal wins
    over the .env file, so you can override a setting for one run.
    """
    if not path.exists():
        return  # Fine in mock mode; get_api_key() will complain if a key is really needed.

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)  # split on the FIRST "=" only; keys may contain "=" in the value
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)  # setdefault = don't overwrite what's already set


# Load .env as soon as any file does `import config`.
load_env_file()


# ---------- 2. Mock mode ----------

# True when MOCK_MODE=1 (or true/yes) in .env or the terminal.
# main.py will also set this to True when you pass --mock.
MOCK_MODE = os.environ.get("MOCK_MODE", "0").strip().lower() in ("1", "true", "yes")

# Text and video both go through OpenRouter (one prepaid key, OPENROUTER_API_KEY).
OPENROUTER_URL = "https://openrouter.ai/api/v1"

# Language models: a DIFFERENT cheap Chinese model for each agent, each from
# a different company (all well under a cent per trip, 1.5-4 seconds per call):
#   planner  -> DeepSeek V4 Flash   (DeepSeek)
#   director -> MiMo V2.6 Flash     (Xiaomi)
#   text     -> Qwen 3.8 Flash      (Alibaba)
# All three follow our JSON schema with thinking turned off (tested on real
# trips). MiniMax M3.1 Flash was rejected: it can't turn thinking off.
# Change any of them in .env without touching code (OpenRouter model ids).
PLANNER_MODEL = os.environ.get("PLANNER_MODEL", "deepseek/deepseek-v4-flash")
DIRECTOR_MODEL = os.environ.get("DIRECTOR_MODEL", "xiaomi/mimo-v2.6-flash")
TEXT_MODEL = os.environ.get("TEXT_MODEL", "qwen/qwen3.8-flash")

# Video agent settings. VIDEO_PROVIDER picks where the clips come from:
#   "openrouter" (default): ByteDance's Seedance 2.0 Mini through OpenRouter,
#       the cheapest Chinese text-to-video model there. About $0.17 per
#       5-second 480p clip (assembly scales it up to 1280x720).
#   "ltx": the free LTX-Video app on Hugging Face. Costs nothing but has a small
#       daily limit (a free HF_TOKEN in .env raises it a little).
# The professor requires a different provider for every agent: DeepSeek
# (planner), Xiaomi (director), Alibaba (text), ByteDance (video), ElevenLabs (audio).
VIDEO_PROVIDER = os.environ.get("VIDEO_PROVIDER", "openrouter").strip().lower()
VIDEO_MODEL = os.environ.get("VIDEO_MODEL", "bytedance/seedance-2.0-mini")  # OpenRouter model id
VIDEO_RESOLUTION = os.environ.get("VIDEO_RESOLUTION", "480p")  # 480p is the cheapest size
# The free LTX app's settings (only used when VIDEO_PROVIDER=ltx).
VIDEO_SPACE = os.environ.get("VIDEO_SPACE", "Lightricks/ltx-video-distilled")
# 704x512 is what the free app makes reliably; assembly scales it to 1280x720.
VIDEO_WIDTH = 704
VIDEO_HEIGHT = 512
# How long each clip is. 3 stops x 5 seconds = a 15-second demo.
VIDEO_CLIP_SECONDS = int(os.environ.get("VIDEO_CLIP_SECONDS") or "5")  # blank in .env = 5
# Give up on one clip after this long (video services sometimes have a queue).
VIDEO_TIMEOUT_SECONDS = 300

ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
ELEVENLABS_MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_multilingual_v2")

# Narration length cap: people speak about 2.5 words per second, so a
# 5-second clip fits about 12 words. If a narration still runs longer than
# its clip, assembly holds the last frame so nothing gets cut off.
NARRATION_MAX_WORDS = int(VIDEO_CLIP_SECONDS * 2.5)


def get_api_key(name: str) -> str:
    """
    Return the API key called `name` (e.g. "OPENROUTER_API_KEY").

    WHY a function instead of reading os.environ directly: if the key is
    missing we want ONE clear message that says how to fix it, not a
    confusing error from deep inside the API library.
    """
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and fill it in, "
            f"or run with --mock to skip real API calls."
        )
    return value



# ---------- 3. One folder per run ----------

def new_run_dir() -> Path:
    """
    Create and return a new folder like output/2026-11-14_153012/.

    WHY one folder per run: results from different trips never overwrite
    each other, and each folder holds everything for that run (plan, clips,
    audio, log, final videos), which makes the report and demo easier.
    """
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = OUTPUT_DIR / stamp
    (run_dir / "clips").mkdir(parents=True, exist_ok=False)  # exist_ok=False: never reuse a folder by accident
    (run_dir / "audio").mkdir()
    return run_dir


# ---------- 4. Agreed file names ----------
# Stop numbers start at 1 to match what the reviewer sees ("Stop 1").
# The video agent and audio agent use these to decide where to save, and
# use .exists() on them to skip files that were already made (so a rerun
# doesn't pay for the same clip twice). Assembly uses them to find the files.

def plan_path(run_dir: Path) -> Path:
    return run_dir / "plan.json"


def clip_path(run_dir: Path, stop_number: int) -> Path:
    return run_dir / "clips" / f"stop_{stop_number}.mp4"


def audio_path(run_dir: Path, stop_number: int) -> Path:
    return run_dir / "audio" / f"stop_{stop_number}.mp3"


def run_log_path(run_dir: Path) -> Path:
    return run_dir / "run_log.csv"


# The final files assembly makes, one set per run.

def silent_preview_path(run_dir: Path) -> Path:
    return run_dir / "preview_silent.mp4"


def voiceover_preview_path(run_dir: Path) -> Path:
    return run_dir / "preview_with_voiceover.mp4"


def description_path(run_dir: Path) -> Path:
    return run_dir / "trip_description.md"


def cloud_url_path(run_dir: Path) -> Path:
    """The video's Cloudinary link, saved so the web page still has it after a restart."""
    return run_dir / "cloud_url.txt"
