# AGENTS.md: how to run stream2vid for your user

You are setting this up for a non-technical user (a student). They want a long lecture or stream turned into a tight, watchable video. Do the work for them: install, ask the few questions below, run, and report where the file is. Don't make them read docs or type commands.

## 1. Install (once)

Requirements: `ffmpeg`, `yt-dlp`, `uv` (Python ≥ 3.12 is fetched by uv). Linux and macOS work natively. On Windows use **WSL** (the ffmpeg filter paths assume POSIX).

```bash
# Linux:   sudo apt install ffmpeg yt-dlp   (or dnf / pacman);  curl -LsSf https://astral.sh/uv/install.sh | sh
# macOS:   brew install ffmpeg yt-dlp uv
uv sync                      # Python deps (faster-whisper, numpy, pillow)
uv sync --extra cuda         # optional, NVIDIA GPU on Linux: much faster transcription
```

Check that `ffmpeg -version`, `yt-dlp --version` and `uv --version` all work. A pip-installed `yt-dlp` is fine, and newer is better because YouTube changes often.

## 2. Ask the user (keep it short)

1. **The video link** (YouTube or anything yt-dlp supports), or a local file path. Required.
2. **Which AI model** for titles, chapters, notes, hook and cut decisions:
   - `claude`: needs the `claude` CLI logged in (uses their Claude subscription).
   - `opencode`: needs the `opencode` CLI. Cheap or free models work well, e.g. `opencode-go/deepseek-v4.1-flash`. List them with `opencode models`.
   - `openai`: any OpenAI-compatible API. Set `S2V_LLM_BASE_URL`, `S2V_LLM_API_KEY`, `S2V_LLM_MODEL`.
   - `none`: no AI. Still cuts pauses, speeds up, transcribes and fixes audio, but no chapters or notes.

   If they don't care, pick what's installed: an OpenCode free model if `opencode` exists, else `claude`, else `none`.
3. **Optional, only if they ask or seem picky**: speed (default 1.25), gameplay b-roll (yes/no), a Shorts feed too.

## 3. Run

```bash
./stream2vid "<link>" --llm opencode --llm-model opencode-go/deepseek-v4.1-flash
# or: --llm claude   |   --llm openai   |   --llm none
```

Output: `output/<video title>.mp4` (1080p, chapters, a soft subtitle track), plus `.srt` and `.description.txt`.

**Expected time** for a 2-hour lecture: download (depends on internet) + ~4 min transcription with a GPU (CPU: 15–40 min) + ~1–3 min AI + ~10–15 min render. The script prints progress; run it in the background and check back. Everything is cached in `work/<video-id>/`, so a re-run after a crash resumes instead of starting over.

**Gameplay b-roll (optional).** Panels show clips from `broll/`. If it's empty, a built-in pixel animation plays instead. To fetch gameplay:
```bash
./stream2vid "broll:minecraft parkour gameplay no copyright"     # or broll:<url>
```
Clips downloaded this way belong to their creators. Fine for private viewing, not for re-uploading.

**Shorts feed (optional, after a normal run):**
```bash
./shorts "<same link>" -n 3 --llm opencode --llm-model opencode-go/deepseek-v4.1-flash
# -> output/shorts/Shorts feed - <title>.mp4
```

## 4. Useful flags

| want | flag |
|---|---|
| preview one part fast (~20 s) | `--clip 12:00-14:00` |
| faster / slower | `--speed 1.4` |
| burn captions into the picture | `--subs burn` (default: selectable track only) |
| no gameplay / no notes panel | `--no-pip` / `--no-notes` |
| less gameplay | `--pip-max 30 --pip-gap 60` |
| keep the original voice tone | `--no-voice-eq` |
| redo only the soundtrack of a finished video | `--audio-only` |
| quicker render | `--out-height 720` |
| force the transcription language | `--lang cs` (default: auto) |

Run `./stream2vid --help` for everything.

## 5. If something breaks

- **Download fails / 403**: update yt-dlp (`pip install -U yt-dlp` or the package manager) and retry. A partial download resumes.
- **Transcription is slow**: there's no GPU. It's normal on CPU (the `small` Whisper model is used automatically). With an NVIDIA GPU, run `uv sync --extra cuda`.
- **The AI step fails** (limit or auth): the run continues without AI features. Fix the backend and re-run; only the AI and render steps redo.
- **Render fails on the GPU encoder**: add `--encoder x264`.
- **Hex**: if the user has the Hex dictation app with its local API, it's used for transcription automatically. Otherwise faster-whisper runs. Nothing to configure.

## Code map (if you need to change something)

- `stream2vid.py`: the pipeline (fetch → VAD → transcript → AI → edit plan → graphics → parallel ffmpeg render).
- `s2v_look.py`: layout, background, sound effects, voice clarity EQ.
- `s2v_cards.py`: slide-change detection, content maps, Pillow cards (chapters, recaps, notes, callouts).
- `s2v_camera.py`: lecture-hall camera support (finds the projection screen).
- `shorts.py`: the Shorts feed experiment.
