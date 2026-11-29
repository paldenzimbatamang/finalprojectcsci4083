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
