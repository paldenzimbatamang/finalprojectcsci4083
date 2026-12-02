# AI Travel Route Preview

**CSCI 4083 Final Project:** a multi-agent AI system that turns a trip idea into a
drone-style video preview, a separate voiceover, and a written trip description.

Type a trip, for example `Lake Tahoe` or `Mobile, AL -> Biloxi, MS -> New Orleans, LA`, and get:

| Output | What it is |
|---|---|
| `preview_silent.mp4` | **Official output.** Silent drone-style video, one clip per stop. Has no audio track. |
| `audio/stop_N.mp3` | AI voiceover for each stop, generated separately from the video |
| `preview_with_voiceover.mp4` | The clips plus the voiceover, with the narration burned in as captions |
| `trip_description.md` | Written description of the trip |
| Cloudinary link | A shareable copy of the voiceover video (optional, see [Cloudinary](#cloudinary-optional)) |

Trips are limited to **5 stops** to keep video costs predictable.

---

## How it works

Five AI agents, one human checkpoint, then assembly and upload. The orchestration is
plain Python we wrote ourselves (`orchestrator.py`). We don't use any agent framework.

```mermaid
flowchart TD
    A["User types a trip"] --> B["1. Planner agent<br/>(DeepSeek)<br/>stops + attractions"]
    B --> C["2. Scene director agent<br/>(Xiaomi MiMo)<br/>one camera shot prompt per stop"]
    C --> D["3. Text agent<br/>(Alibaba Qwen)<br/>trip description + narration per stop"]
    D --> E{"HUMAN REVIEW<br/>approve / edit / regenerate / quit"}
    E -- "regenerate (with feedback)" --> B
    E -- "approve" --> F["4. Video agent<br/>(ByteDance Seedance)<br/>clips/stop_N.mp4, silent"]
    E -- "approve" --> G["5. Audio agent<br/>(ElevenLabs)<br/>audio/stop_N.mp3"]
    F --> H["Assembly<br/>(Python + ffmpeg, not an agent)"]
    G --> H
    H --> I["preview_silent.mp4<br/>preview_with_voiceover.mp4<br/>trip_description.md"]
    I --> J["Upload to Cloudinary<br/>(optional, not an agent)"]
```

**How the agents share data:** every agent works on one shared `TripPlan` object
(see `models.py`). Each agent fills in its own fields and hands the plan back to the
orchestrator. Agents never call each other.

**Why the human review comes before video:** video is the slowest and most expensive
step. A person checks the stops, shot prompts and narration *before* any money is
spent on video or voice.

**Speed:** the video and audio agents run at the same time, and all clips are made at
the same time, so a run takes about as long as its slowest clip. Planning (agents 1–3)
takes about 5–10 seconds.

**How clips and narration line up:** each clip is 5 seconds, so narration is capped at
about 12 words (people speak about 2.5 words per second). If a narration still runs
longer than its clip, assembly holds the clip's last frame until the narration ends.
The voiceover is normalized to -16 LUFS, the usual loudness for online video.

### Agents and providers

Every agent uses a different model from a different company.

| # | Agent | Provider (model) | Input → Output |
|---|---|---|---|
| 1 | Planner | DeepSeek (`deepseek/deepseek-v4-flash`) | Trip text → up to 5 stops with attractions |
| 2 | Scene director | Xiaomi (`xiaomi/mimo-v2.6-flash`) | Stops → one cinematic camera prompt per stop |
| 3 | Text | Alibaba (`qwen/qwen3.8-flash`) | Plan → trip description + one narration line per stop |
| 4 | Video | ByteDance (`bytedance/seedance-2.0-mini`, 480p) | Shot prompt → one silent 5-second clip per stop |
| 5 | Audio | ElevenLabs | Narration → one mp3 per stop |
| – | Assembly (not an agent) | ffmpeg | Clips + mp3s → final files |
| – | Upload (not an agent) | Cloudinary | Final video → shareable link |

Agents 1–4 are called through [OpenRouter](https://openrouter.ai) with one prepaid key.
Agents 1–3 must answer in a fixed JSON shape (a JSON schema), so the code never has to
guess at free-form text. The narration and scene schemas have one required field per
stop (`stop_1`, `stop_2`, ...), so the model can't return the wrong number of lines.
Any model can be swapped in `.env` without touching code.

**Cost per trip (approximate):** text under 1 cent; video about $0.17 per clip
(3 stops ≈ $0.50); plus ElevenLabs characters for the voiceover.

---

## Professor's requirements

| # | Requirement | How we meet it |
|---|---|---|
| 1 | At least 4 agents | Five: Planner, Scene director, Text, Video, Audio |
| 2 | Custom Python orchestration, no agent frameworks | `orchestrator.py` is plain Python function calls. No LangChain, LangGraph, CrewAI, AutoGen, or OpenAI Agents SDK. |
| 3 | At least one human-in-the-loop point | `human_review.py` (command line) and the review page (web): a person approves, edits, or regenerates the plan before any video is made |
| 4 | Video, audio, and text agents use different providers | Every agent has its own provider: DeepSeek, Xiaomi, Alibaba, ByteDance, ElevenLabs |
| 5 | Video preview has no audio; voiceover generated separately | Assembly builds `preview_silent.mp4` with no audio track; a test uses `ffprobe` to confirm it has no audio stream |
| 6 | Every team member understands the code | Beginner-friendly comments explaining *why*; each person owns and can explain their files |

---

## Team

| Person | Builds |
|---|---|
| Palden | `config.py`, `models.py`, orchestrator, human review, assembly, mock media, `main.py`, shared tests, planner agent, text agent, repo |
| Dipesh | The entire video agent, `agents/video_agent.py`, from scratch: mock mode, the loop over stops, the Veo call, file handling, and its tests |
| Anjit | The entire audio agent, `agents/audio_agent.py`, from scratch: mock mode, the loop over stops, the ElevenLabs call, file handling, and its tests |
| Everyone | Report and slides (Google Docs; final PDFs go in `docs/`) |

---

## For Dipesh and Anjit: how to add your agent

**Status:** the audio agent is implemented with mock generation, an ElevenLabs
code path, file reuse, temporary-file cleanup, and offline tests. Live ElevenLabs
generation was verified on November 26, 2026 with a replacement API key: the MP3
decoded successfully, and Anjit confirmed it sounded good. The video agent
is still empty. This section is the contract your agent must meet so it plugs into
the rest of the pipeline.

### How your agent fits into the pipeline
1. The planner and text agents fill in a `TripPlan` (see `models.py`).
2. A person approves the plan in the human review step.
3. The orchestrator calls **your** function once, with the approved plan and the
   run's output folder.
4. Your function makes one file per stop and returns the list of file paths.
5. Assembly finds your files by their standard names (see below) and builds the final videos.

Agents never call each other. You only read from the `TripPlan`; don't change it.

### The function the orchestrator will call (required names and signatures)

| | Dipesh (video) | Anjit (audio) |
|---|---|---|
| File | `agents/video_agent.py` | `agents/audio_agent.py` |
| Function | `make_clips(plan: TripPlan, run_dir: Path) -> list[Path]` | `make_voiceovers(plan: TripPlan, run_dir: Path) -> list[Path]` |
| What it reads from each stop | `stop.video_prompt` | `stop.narration` (≤ ~20 words) |
| What it makes per stop | One playable, **silent** `.mp4` | One playable `.mp3` |
| Where each file goes | `config.clip_path(run_dir, n)` → `clips/stop_N.mp4` | `config.audio_path(run_dir, n)` → `audio/stop_N.mp3` |
| What it returns | The list of clip paths, **in stop order** | The list of mp3 paths, **in stop order** |
| SDK (real mode) | `google-genai` (Vertex AI mode, not a Gemini API key) | `elevenlabs` |
| Settings to use | `config.get_google_project()`, `config.GOOGLE_CLOUD_LOCATION`, `config.VEO_MODEL`, `config.VEO_RESOLUTION`, `config.VEO_CLIP_SECONDS` | `config.get_api_key("ELEVENLABS_API_KEY")`; add `ELEVENLABS_VOICE_ID` and `ELEVENLABS_MODEL` to `config.py` and `.env.example` |

Stop numbers `n` start at **1** (Stop 1, Stop 2, ...), matching what the reviewer sees.

**Suggested (not required) structure:** a small helper that makes *one* file, which
`make_clips()` / `make_voiceovers()` call in a loop. For example
`generate_clip(prompt: str, out_path: Path) -> None` or
`generate_narration_audio(text: str, out_path: Path) -> None`. It saves the file at
`out_path` and raises an exception if anything fails.

### Mock-mode requirements
- Check `config.MOCK_MODE` **when your function runs** (write `config.MOCK_MODE`, not
  `from config import MOCK_MODE`).
- In mock mode: **no API calls, no API key needed, no cost.**
- Mock files must still be real, playable media files, because assembly joins them:
  - **Video:** a silent 1280x720 `.mp4`, `config.VEO_CLIP_SECONDS` long.
  - **Audio:** an `.mp3` roughly as long as the narration would take to say (about
    2.5 words per second). That way mock mode also tests assembly's slow-down/freeze logic.
- `mock_media.py` already has ffmpeg helpers you may use for this:
  `make_mock_clip(out_path, stop_number, seconds)` and `make_mock_audio(out_path, text)`.

### File-saving requirements
- **Skip files that already exist.** If `stop_N.mp4` / `stop_N.mp3` is already there
  from an earlier run, don't make it again (reruns must never pay twice). Still include
  its path in the returned list.
- **Never leave a broken file under the final name.** Save to a temporary file first
  (for example `stop_N.partial.mp4`) and rename it to the final name only after it's
  completely finished. Otherwise a crash halfway through leaves a half-made file that
  gets skipped forever on later runs.
- Use the `config` path helpers. Don't invent your own file names or folders.
- Print a short progress line per stop, e.g. `[video] Stop 2: making clip for Biloxi, MS...`.

### Error-handling requirements
- If anything fails (bad key, network error, the API refuses, a timeout), **raise an
  exception with a clear, plain-English message** saying what went wrong and how to fix it.
- Don't silently skip a stop, and don't return a path to a file that doesn't exist.
- **Video only:** Veo jobs are slow ("long-running"). Check on the job every ~10 seconds
  and give up with a clear error after a few minutes. Ask for no audio if the model has
  that option. Assembly also removes any audio track as a safety net.

### Other rules
- Add your SDK to `requirements.txt` with a pinned version.
- Write tests: `tests/test_video_agent.py` / `tests/test_audio_agent.py`, running in mock
  mode so they're free. At minimum, check one file per stop, correct names and order,
  skipping existing files, and no leftover `.partial` files.
- **Dipesh, first task:** make one real Veo test call and find out whether Vertex AI
  needs a Cloud Storage bucket for the output. If it does, add a `GCS_OUTPUT_BUCKET`
  setting.

**How to test:**
1. Mock tests (free): `pytest tests/test_video_agent.py` or `pytest tests/test_audio_agent.py`
   *(once you've written them)*
2. One real run with a **1-stop trip** to keep the cost low:
   `python main.py "Lake Tahoe"` *(coming soon)*
3. Open the file in `output/<run>/clips/` or `output/<run>/audio/` and check it plays.
Who built what, from the git history.

**Dipesh**
- Video agent (`agents/video_agent.py`): mock mode, the free LTX-Video app, then ByteDance
  Seedance through OpenRouter with every clip made at the same time, and its tests
- Scene director agent (`agents/director_agent.py`) and the shared "ask a model for JSON"
  helper (`llm.py`)
- Moved the planner and text agents to their own cheap OpenRouter models (DeepSeek, Qwen),
  so every agent uses a different provider
- Orchestrator (`orchestrator.py`) and the command line (`main.py`), with video and audio
  running at the same time
- Assembly (`assembly.py`): the silent preview, the voiceover video with captions, voice
  leveled to -16 LUFS, and the trip description
- Web app (`web.py`, `templates/`): trip form, review page, progress page, video gallery
- Cloudinary upload (`cloud_upload.py`)
- Railway hosting: gunicorn, ffmpeg, the site password, and the sample videos
- Moved the ElevenLabs key out of the code into `.env`
- Tests for all of the above, and this README

**Palden**
- Repo and project setup: `config.py`, `models.py`, `mock_media.py`, the first agent stubs
- Planner agent, first version: structured output, retries, input checks, mock mode, tests
- Text agent mock mode
- Human review (`human_review.py`)
- Claude mode for the planner and text agents (on `main`)

**Anjit**
- Audio agent (`agents/audio_agent.py`): ElevenLabs voiceover, one mp3 per stop
- Audio reliability, failure tests, and offline and live checks (pull request #1)

**Everyone:** report and slides (Google Docs; final PDFs go in `docs/`)

---

## Project structure

```
main.py               command-line version: plan, review in the terminal, produce
web.py                web version: the same pipeline in the browser
templates/            the web pages (home + gallery, review, video page, all videos)
orchestrator.py       runs every step in order, times it, writes run_log.csv
human_review.py       approve / edit / regenerate / quit (command line)
assembly.py           ffmpeg: builds the final videos and the description
cloud_upload.py       posts the finished video to Cloudinary
llm.py                shared "ask a model for JSON" helper (OpenRouter)
mock_media.py         fake clips and audio for mock mode
models.py             TripPlan + Stop: the shared data format
config.py             settings, .env loading, run folders, file names
agents/
  planner_agent.py    DeepSeek: stops and attractions
  director_agent.py   Xiaomi MiMo: one camera shot prompt per stop
  text_agent.py       Alibaba Qwen: description and narration
  video_agent.py      ByteDance Seedance (or the free LTX-Video app): silent clips
  audio_agent.py      ElevenLabs: one mp3 per stop
tests/                pytest tests, all run in mock mode (free, offline)
output/               one folder per run (not committed)
demo_runs/            3 sample videos made with the real agents, copied into output/ at startup
```

---

## Setup

### 1. Python 3.12
```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. ffmpeg (needed even in mock mode)
```bash
brew install ffmpeg                # macOS
sudo apt install ffmpeg            # Ubuntu/Debian
winget install Gyan.FFmpeg         # Windows
```
Check it worked: `ffmpeg -version` and `ffprobe -version`

### 3. Settings file
```bash
cp .env.example .env
```
Then fill in `.env`. **Never commit `.env`.** It's already in `.gitignore`.
In mock mode you can leave every key blank.

| Setting | Needed for | Where to get it |
|---|---|---|
| `OPENROUTER_API_KEY` | Agents 1–4 | [openrouter.ai/keys](https://openrouter.ai/keys). Use a normal API key, not a management key. Add a few dollars of credits. |
| `ELEVENLABS_API_KEY` | Audio agent | [elevenlabs.io](https://elevenlabs.io) → API keys |
| `CLOUDINARY_URL` | Optional upload | See [Cloudinary](#cloudinary-optional) |
| `HF_TOKEN` | Only with `VIDEO_PROVIDER=ltx` | Free token from Hugging Face |

### Cloudinary (optional)
To get a shareable link for every finished video, copy the **API environment variable**
from your Cloudinary dashboard into `.env`:
```
CLOUDINARY_URL=cloudinary://API_KEY:API_SECRET@CLOUD_NAME
```
Videos upload to the `travel_previews/` folder, named after their run folder. Leave it
blank to skip the upload. If an upload fails, the run still finishes and the video stays
on your computer; `run_log.csv` records the error.

---

## Running

### Web page (recommended for the demo)
```bash
python web.py --port 5050          # real mode, uses the keys in .env
python web.py --port 5050 --mock   # free: placeholder text, clips, and audio
```
Open http://127.0.0.1:5050. (On macOS, port 5000 is taken by AirPlay Receiver.)

| Page | What it does |
|---|---|
| `/` | Type a trip; the newest videos made on this site appear below |
| `/runs/<id>/review` | **Human review:** edit stops, shot prompts, and narration, then approve, regenerate with feedback, or quit |
| `/runs/<id>` | Progress while the video is made, then the video (the Cloudinary copy when there is one) and download links |
| `/videos` | Every video made on this site |

Run locally, the server only listens on your own computer (127.0.0.1). Online, every page
needs the site password (see [Hosting](#hosting)). It only serves the final files by name,
refuses form posts from other websites, and makes one video at a time.

### Command line
```bash
python main.py "Mobile, AL -> Biloxi, MS -> New Orleans, LA" --mock   # free
python main.py "Lake Tahoe"                                            # real
```

Each run creates `output/<date_time>/` containing `plan.json`, `run_log.csv`
(step, seconds, ok/failed, error), `clips/`, `audio/`, and the final files.
**Reruns skip any clip or mp3 that already exists**, so you never pay for the same file twice.

### Tests
```bash
pytest
```
Every test runs in mock mode or against a fake server, so the tests are free and work offline.

---

## Hosting

The site runs on [Railway](https://railway.com) (Hobby plan), set up like Railway's
[Flask template](https://github.com/railwayapp-templates/flask):

| File | What it does |
|---|---|
| `railway.json` | Starts the site with `gunicorn web:app --workers 1 --threads 8`; restarts it up to 10 times if it crashes |
| `railpack.json` | Installs ffmpeg on the server (assembly needs it) |
| `.python-version` | Python version for Railway |

**One worker on purpose:** the review state and the "one video at a time" lock live in
memory. Two workers would each have their own copy. The 8 threads let pages load
while a video is being made. Gunicorn listens on Railway's `PORT` by itself.

### Deploy steps
1. In Railway, create a project from this GitHub repo.
2. Under **Variables**, add `OPENROUTER_API_KEY`, `ELEVENLABS_API_KEY`, `CLOUDINARY_URL`,
   and `SITE_PASSWORD`. Railway reads these instead of `.env` (which is never committed).
3. Under **Settings → Networking**, click **Generate Domain**.
4. Optional: add a **Volume** mounted at `/app/output`. Without one, the gallery empties
   on every redeploy (the Cloudinary copies stay).

**Sample videos:** at startup the site copies the 3 runs in `demo_runs/` into `output/`
(unless they're already there), so even a fresh deploy has videos in its gallery.

**The password:** online, the browser asks for a password on every page (any username,
the password is `SITE_PASSWORD`), so strangers can't spend the API credits. If
`SITE_PASSWORD` isn't set, every page answers "503" instead of running open. On your
own computer (`python web.py`) no password is needed.

---

## Rules for contributors
- Don't commit API keys or `.env`.
- In your code, read settings as `config.MOCK_MODE`, not `from config import MOCK_MODE`
  (the second form won't see `--mock`).
- Every agent must support mock mode.
- Keep code simple and commented. You must be able to explain every line you commit.

---

## Status

- [x] Shared data format, settings, mock media
- [x] Planner, scene director, and text agents (a different model for each)
- [x] Video agent (Seedance through OpenRouter; free LTX-Video app as a fallback)
- [x] Audio agent (ElevenLabs)
- [x] Human review (command line and web)
- [x] Assembly, captions, loudness, Cloudinary upload
- [x] `main.py`, orchestrator, web page with gallery
- [x] Tests (all mock mode)
- [x] Online hosting on Railway (see [Hosting](#hosting))
- [ ] Report + slides

### Audio-only verification

To try the audio agent by itself, install ffmpeg and run from the project root:

```bash
python3 mock_audio.py
```

This creates two playable beep MP3s in `output/audio_mock/audio/`. It always
forces mock mode, even when `.env` has `MOCK_MODE=0`; no API key, ElevenLabs SDK,
or credits are needed. Beep duration follows the narration's word count.
On macOS, install ffmpeg with `brew install ffmpeg` if it is missing.

To test your own text, repeat `--narration` for each stop:

```bash
python3 mock_audio.py --output-dir output/my_audio_test --narration "Welcome to Mobile." --narration "Next stop, Biloxi."
```

Existing nonempty audio files are reused. Choose a new output directory when
changing the narration so you generate fresh recordings.

With the project virtual environment active and ffmpeg on PATH, run:

```bash
python -m pytest tests/test_audio_agent.py tests/test_audio_failures.py -q
```

These tests are offline. They check actual mock MP3 decoding, stop order, reuse,
missing-key handling, interrupted and empty streams, and temporary-file cleanup.
The failure-only tests also run without pytest or ffmpeg:

```bash
python3 -m unittest discover -s tests -p test_audio_failures.py
```

Mock audio is a beep, not spoken narration. On November 26, 2026, all 9 offline
audio tests passed in a temporary Python 3.9 environment with pytest 8.4.2 and
ffmpeg. A separate live ElevenLabs request using the replacement key generated
a valid MP3; decoding succeeded and Anjit confirmed the recording sounded good.
The project's Python 3.12 dependency environment has not yet been verified.
Keep API keys in the ignored local `.env` and generated recordings in `output/`;
neither belongs in a commit.


Demo

https://github.com/user-attachments/assets/a101850c-73f4-4ca0-ba4e-6e6a6d93a825






