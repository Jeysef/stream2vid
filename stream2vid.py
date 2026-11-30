#!/usr/bin/env python3
"""stream2vid - turn a long lecture / stream into a tight, YouTube-style video.

Pipeline (every stage is cached in work/<id>/, so re-runs are instant):
  1. fetch       yt-dlp download (or use a local file)
  2. audio       16 kHz mono PCM for analysis
  3. vad         Silero VAD -> speech regions (pauses get cut)
  4. transcribe  faster-whisper on GPU, word timestamps
  5. ai          (optional) claude CLI -> title, summary, chapters, dead-air cuts
  6. edit        build the edit list, jump-cut punch-in zooms
  7. subs        word-highlighted burned-in captions + chapter title cards (ASS), SRT
  8. render      one ffmpeg pass: cut, zoom, captions, speed-up, audio cleanup, NVENC
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T0 = time.time()


# ----------------------------------------------------------------- utilities
def log(msg: str) -> None:
    el = time.time() - T0
    print(f"[{int(el // 60):02d}:{int(el % 60):02d}] {msg}", flush=True)


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], **kw)
    if r.returncode != 0:
        sys.exit(f"command failed ({r.returncode}): {' '.join(map(str, cmd))[:400]}")
    return r


def hms(sec: float, always_hours: bool = False) -> str:
    sec = max(0, int(round(sec)))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if (h or always_hours) else f"{m}:{s:02d}"


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def ensure_cuda_libs() -> None:
    """pip-installed cuBLAS/cuDNN must be on LD_LIBRARY_PATH before the process
    starts, so re-exec ourselves once with it set."""
    if os.environ.get("_S2V_LDPATH"):
        return
    import site
    dirs = []
    for sp in site.getsitepackages():
        dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
    if not dirs:
        return
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(dirs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    env["_S2V_LDPATH"] = "1"
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


# ------------------------------------------------------------------- 1 fetch
def fetch(src: str, work_root: Path, height: int) -> tuple[Path, Path, dict]:
    p = Path(src).expanduser()
    if p.exists():
        p = p.resolve()
        vid = re.sub(r"\W+", "_", p.stem)[:40] + "_" + hashlib.sha1(str(p).encode()).hexdigest()[:6]
        wd = work_root / vid
        wd.mkdir(parents=True, exist_ok=True)
        return wd, p, {"title": p.stem, "id": vid}

    m = re.search(r"(?:v=|youtu\.be/|/live/|/shorts/|/embed/)([\w-]{11})", src)
    if m:                                           # already downloaded -> no network needed
        wd = work_root / m.group(1)
        if (wd / "source.mp4").exists() and (wd / "info.json").exists():
            return wd, wd / "source.mp4", load_json(wd / "info.json")
    log("fetching video info")
    info = json.loads(run(["yt-dlp", "-J", "--no-playlist", "--no-warnings", src],
                          capture_output=True, text=True).stdout)
    wd = work_root / re.sub(r"[^\w-]", "_", info["id"])
    wd.mkdir(parents=True, exist_ok=True)
    meta = {k: info.get(k) for k in ("id", "title", "duration", "language", "webpage_url", "uploader")}
    meta["max_height"] = max([f.get("height") or 0 for f in info.get("formats", [])] + [0])
    save_json(wd / "info.json", meta)
    out = wd / "source.mp4"
    if not out.exists():
        log(f"downloading '{meta['title']}' ({hms(meta.get('duration') or 0)}) at <= {height}p")
        fmt = (f"bv*[height<={height}][vcodec^=avc1]+ba[ext=m4a]/bv*[height<={height}]+ba"
               f"/b[height<={height}]/b")
        run(["yt-dlp", "--no-playlist", "--no-warnings", "-q", "--progress", "-N", "8",
             "-R", "50", "--fragment-retries", "50", "--socket-timeout", "30",
             "-f", fmt, "--merge-output-format", "mp4", "-o", wd / "dl.%(ext)s", src])
        (wd / "dl.mp4").replace(out)
        meta["height"] = probe(out)["h"]
        save_json(wd / "info.json", meta)
    return wd, out, meta


def probe(path: Path) -> dict:
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
            capture_output=True, text=True)
    d = json.loads(r.stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    fps = Fraction(v.get("avg_frame_rate") or v["r_frame_rate"])
    if not fps or fps > 120:
        fps = Fraction(v["r_frame_rate"])
    fps = fps.limit_denominator(1001)
    return {"w": int(v["width"]), "h": int(v["height"]), "fps": fps,
            "dur": float(d["format"]["duration"])}


# ------------------------------------------------------------------- 2 audio
def load_audio(wd: Path, src: Path):
    import numpy as np
    raw = wd / "audio16k.s16"
    if not raw.exists():
        log("extracting audio")
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-vn", "-ac", "1",
             "-ar", "16000", "-f", "s16le", raw.with_suffix(".tmp")])
        raw.with_suffix(".tmp").replace(raw)
    return np.fromfile(raw, dtype=np.int16).astype(np.float32) / 32768.0


# --------------------------------------------------------------------- 3 vad
def vad(wd: Path, audio, min_pause: float, pad: float) -> list[list[float]]:
    key = f"vad_p{min_pause}_pad{pad}.json"
    f = wd / key
    if f.exists():
        return load_json(f)
    log("detecting speech (Silero VAD)")
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(threshold=0.5, min_speech_duration_ms=150,
                      min_silence_duration_ms=int(min_pause * 1000),
                      speech_pad_ms=int(pad * 1000))
    ts = get_speech_timestamps(audio, opts)
    segs = [[t["start"] / 16000, t["end"] / 16000] for t in ts]
    save_json(f, segs)
    return segs


# -------------------------------------------------------------- 4 transcribe
def whisper_chunks(speech: list[list[float]], max_len: float = 28.0) -> list[dict]:
    """Group VAD speech regions into <=30 s windows for batched Whisper."""
    chunks, cur = [], None
    for s, e in speech:
        while e - s > max_len:                      # very long uninterrupted speech
            if cur:
                chunks.append(cur)
                cur = None
            chunks.append({"start": s, "end": s + max_len})
            s += max_len
        if cur and e - cur["start"] <= max_len and s - cur["end"] < 2.0:
            cur["end"] = e
        else:
            if cur:
                chunks.append(cur)
            cur = {"start": s, "end": e}
    if cur:
        chunks.append(cur)
    return chunks


HEX_API = Path.home() / ".local/share/hex/local-api.json"
HEX_PREFERRED = ["parakeet_ultra", "parakeet_v3", "orukeet", "nemotron_3_5_asr", "qwen3_asr06_b",
                 "whisper_large_v3_turbo"]


def hex_conn(start: bool = True):
    """(base_url, token, installed multilingual model) of the running Hex app, or None."""
    import urllib.request
    for attempt in range(2):
        try:
            d = load_json(HEX_API)
            base, tok = f"http://127.0.0.1:{d['port']}", d["token"]
            req = urllib.request.Request(base + "/models", headers={"Authorization": f"Bearer {tok}"})
            models = json.loads(urllib.request.urlopen(req, timeout=5).read())
            inst = {m["id"]: m for m in models if m.get("installed")}
            for mid in HEX_PREFERRED:
                if mid in inst:
                    return base, tok, mid
            return None
        except Exception:
            if attempt == 0 and start and shutil.which("hex") and HEX_API.parent.exists():
                subprocess.run(["hex", "start"], capture_output=True, timeout=60)
                continue
            return None
    return None


def words_to_segments(words: list[dict]) -> list[dict]:
    """Group timed words into sentence-ish lines (used by the AI step and captions)."""
    segs, cur = [], []
    for w in words:
        if cur and (w["s"] - cur[-1]["e"] > 1.0 or w["s"] - cur[0]["s"] > 15):
            segs.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.?!]$", w["w"]) and w["e"] - cur[0]["s"] > 2.0:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return [{"start": c[0]["s"], "end": c[-1]["e"], "text": " ".join(x["w"] for x in c), "words": c}
            for c in segs]


def guess_lang(text: str) -> str | None:
    if not text:
        return None
    cz = sum(text.count(c) for c in "ěščřžůĚŠČŘŽŮ")
    sk = sum(text.count(c) for c in "ľĺŕôäĽĹŔÔ")
    letters = sum(ch.isalpha() for ch in text) or 1
    if sk / letters > 0.002 and sk > cz / 4:
        return "sk"
    if cz / letters > 0.004:
        return "cs"
    if all(ord(ch) < 128 for ch in text[:5000]):
        return "en"
    return None


def transcribe_hex(wd: Path, speech, conn, lang: str | None) -> dict:
    import io
    import urllib.request
    import wave
    base, tok, model = conn
    raw = wd / "audio16k.s16"
    pcm = raw.read_bytes()
    chunks = whisper_chunks(speech, max_len=110.0)
    total = sum(c["end"] - c["start"] for c in chunks)
    log(f"transcribing with Hex ({model}), {len(chunks)} chunks, {hms(total)} of speech")
    q = f"model={model}&language={lang or 'auto'}&timestamps=word"
    # per-chunk progress is saved, so an interrupted run (e.g. Hex auto-updating) resumes
    ppath = wd / "transcript_hex.partial.json"
    partial = load_json(ppath) if ppath.exists() else {}
    words, done, last = [], 0.0, time.time()
    for ci, c in enumerate(chunks):
        key = f"{c['start']:.2f}-{c['end']:.2f}"
        if key in partial:
            words += partial[key]
            done += c["end"] - c["start"]
            continue
        a = max(0, int((c["start"] - 0.2) * 16000))
        b = min(len(pcm) // 2, int((c["end"] + 0.2) * 16000))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm[a * 2:b * 2])
        body = buf.getvalue()
        res = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(f"{base}/transcriptions?{q}", data=body, method="POST",
                                             headers={"Authorization": f"Bearer {tok}", "Content-Type": "audio/wav"})
                res = json.loads(urllib.request.urlopen(req, timeout=600).read())
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")
                if "disabled" in msg:
                    sys.exit("Hex refused file transcription/timestamps - run:  "
                             "hex labs on transcribe-files && hex labs on api-timestamps")
                err = f"{e.code} {msg[:200]}"
            except Exception as e:                    # Hex restarted / updated: reconnect
                err = str(e)
            log(f"  Hex request failed ({err[:80]}), reconnecting (attempt {attempt + 1}/6)")
            time.sleep(3 * (attempt + 1))
            conn2 = hex_conn(start=True)
            if conn2:
                base, tok, _ = conn2
        if res is None:
            sys.exit("Hex transcription keeps failing; re-run to resume, or use --asr whisper")
        off = a / 16000
        cw_ = []
        for w in res.get("words", []):
            t = w["text"].strip()
            if t:
                cw_.append({"s": round(off + w["startMs"] / 1000, 3), "e": round(off + w["endMs"] / 1000, 3), "w": t})
        words += cw_
        partial[key] = cw_
        if ci % 5 == 0:
            save_json(ppath, partial)
        done += c["end"] - c["start"]
        if time.time() - last > 15:
            log(f"  ... {100 * done / total:.0f}%")
            last = time.time()
    save_json(ppath, partial)
    words.sort(key=lambda w: w["s"])
    segs = words_to_segments(words)
    language = lang or guess_lang(" ".join(s["text"] for s in segs))
    return {"language": language, "model": f"hex:{model}", "segments": segs, "speech_sec": total}


def cuda_libs_ok() -> bool:
    """ctranslate2 sees a GPU even without cuBLAS/cuDNN installed - and then crashes mid-run."""
    import ctypes
    names = (["cublas64_12.dll", "cudnn_ops64_9.dll"] if os.name == "nt"
             else ["libcublas.so.12", "libcudnn_ops.so.9"])
    try:
        for n in names:
            ctypes.CDLL(n)
        return True
    except OSError:
        return False


def transcribe(wd: Path, audio, speech, model_name: str, lang: str | None, device: str,
               asr: str = "auto") -> dict:
    if asr in ("auto", "hex"):
        f = wd / "transcript_hex.json"
        if f.exists():
            return load_json(f)
        conn = hex_conn()
        if conn:
            res = transcribe_hex(wd, speech, conn, lang)
            save_json(f, res)
            log(f"transcript: {len(res['segments'])} lines, language={res['language']}")
            return res
        if asr == "hex":
            sys.exit("Hex is not reachable (is it installed and running? `hex start`)")
        log("Hex not available - falling back to faster-whisper")
    f = wd / f"transcript_{model_name}.json"
    if f.exists():
        return load_json(f)
    from faster_whisper import BatchedInferencePipeline, WhisperModel
    if device == "auto":
        try:
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    if device == "cuda" and not cuda_libs_ok():
        log("NVIDIA GPU found but CUDA libraries missing - using CPU "
            "(for ~10x faster transcription run: uv sync --extra cuda)")
        device = "cpu"
    model = None
    if device == "cuda":
        try:
            model = WhisperModel(model_name, device="cuda", compute_type="int8_float16")
        except Exception as ex:
            log(f"GPU whisper unavailable ({str(ex)[:80]}); using CPU")
            device = "cpu"
    if model is None:
        if model_name == "large-v3-turbo":
            model_name = "small"        # turbo on CPU would take ~an hour per lecture
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
    log(f"transcribing with whisper {model_name} on {device}")
    pipe = BatchedInferencePipeline(model)
    chunks = whisper_chunks(speech)
    total = sum(c["end"] - c["start"] for c in chunks)
    seg_iter, info = pipe.transcribe(
        audio, language=lang, word_timestamps=True, batch_size=8 if device == "cuda" else 4,
        vad_filter=False, clip_timestamps=chunks, without_timestamps=False,
        condition_on_previous_text=False, beam_size=5)
    out, done, last = [], 0.0, time.time()
    for s in seg_iter:
        words = [{"s": round(w.start, 3), "e": round(w.end, 3), "w": w.word} for w in (s.words or [])]
        out.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(), "words": words})
        done = s.end
        if time.time() - last > 15:
            log(f"  ... transcribed up to {hms(done)}")
            last = time.time()
    res = {"language": info.language, "model": model_name, "segments": out, "speech_sec": total}
    save_json(f, res)
    log(f"transcript: {len(out)} segments, language={info.language}")
    return res


# ---------------------------------------------------------------------- 5 ai
AI_PROMPT = """You are a top YouTube editor turning a recorded university lecture into an engaging long-form YouTube video that students actually want to watch to the end.
Below is the machine transcript (may contain recognition errors), one numbered line per segment: [line] start-time text

Return ONLY one JSON object, no prose, no markdown fences:
{
 "title": "catchy but accurate YouTube title, max ~60 characters, in the lecture's language",
 "summary": "2-4 sentence description of what is covered, in the lecture's language",
 "hook": {"from": <line>, "to": <line, inclusive>},
 "chapters": [{"line": <first line number of the chapter>, "title": "<2-5 words>", "points": ["<what it covers, max 6 words>", "...", "..."], "recap": ["<key takeaway, max 10 words>", "...", "..."]}],
 "highlights": [{"line": <line>, "title": "<2-5 words>", "body": "<optional, max 10 words>"}],
 "notes": [{"line": <line>, "text": "<max 9 words>"}],
 "cut": [{"from": <line>, "to": <line, inclusive>, "reason": "<few words>"}]
}

hook: the single most intriguing 8-20 second moment of the whole lecture - a surprising fact, a vivid real-world example, a provocative question, or a funny moment - that makes sense without context and makes a viewer want to keep watching. It is shown as a cold-open teaser before the title. Complete sentences only. Never the greeting or organisational talk.

chapters: 6-15 chapters at real topic changes, the first one at line 0, each at least ~2 minutes long. Short, punchy titles. points = exactly 3 bullets previewing what the chapter covers. recap = 2-3 concrete things a student must remember from that chapter (facts, definitions, numbers - not vague statements), factually correct. All text in the lecture's language.

highlights: on-screen callout cards for the key takeaways, definitions, numbers and "this is important / exam" moments - roughly one every 3-5 minutes, placed at the line where it is said. title = the punchy key term or fact (e.g. "SNMP = UDP 161"), body = optional one-line explanation. Lecture's language. Must be factually correct.

notes: the notes a sharp student would write while listening - one every 20-40 seconds of lecture across the WHOLE lecture, placed at the line where the point is made. Each note is a concrete fact, definition, number, cause/effect or example from what the teacher SAYS (especially things not written on the slides), max 9 words, no filler, in the lecture's language. Use "→", "=", ":" to stay short.

cut: be CONSERVATIVE - only remove lines whose spoken content adds nothing for a student:
- setup / mic checks / chit-chat before the lecture really starts
- technical problems (projector, laptop, stream, microphone) and the talk while fixing them
- telling students to be quiet, small talk unrelated to the subject
- long digressions clearly unrelated to the course
- transcription garbage / hallucinations (repeated phrases, credits like "Titulky vytvořil ...", foreign-language text that does not fit)
Silence, pauses and breaks are already removed automatically - never cut a line just because a break is next to it; "from".."to" removes exactly those lines, inclusive.
ALWAYS KEEP: explanations, examples, demos, questions and answers, anything possibly exam-relevant, and any practical information for students (exams, tests, deadlines, projects, grading, homework, schedule changes, who teaches next time, where to find materials, servers/tools/VPN they can use). When unsure, keep it. An empty list is fine.

TRANSCRIPT:
"""
AI_VERSION = 4


# ---- pluggable LLM backend: claude CLI | opencode CLI | any OpenAI-compatible API | none
LLM = {"backend": "auto", "model": ""}


def llm_backend() -> str:
    b = LLM["backend"]
    if b != "auto":
        return b
    if os.environ.get("S2V_LLM_BASE_URL"):
        return "openai"
    if shutil.which("claude"):
        return "claude"
    if shutil.which("opencode"):
        return "opencode"
    return "none"


def llm_call(prompt: str, cwd: Path) -> str:
    """Send one prompt, return the model's text reply. Raises on failure."""
    b, model = llm_backend(), LLM["model"]
    if b == "none":
        raise RuntimeError("no LLM configured (--llm claude|opencode|openai)")
    if b == "claude":
        # use the claude.ai subscription login: drop API-key env vars and skip user settings
        # (an apiKeyHelper there would route to pay-as-you-go credits)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("CLAUDECODE", "CLAUDE_CODE", "CLAUDE_AGENT", "ANTHROPIC_"))}
        r = subprocess.run(["claude", "-p", "--setting-sources", "project", "--model", model or "sonnet",
                            "--tools", "", "--output-format", "json", "--no-session-persistence"],
                           input=prompt, capture_output=True, text=True, env=env, timeout=900, cwd=cwd)
        if r.returncode != 0 and "{" not in r.stdout:
            raise RuntimeError(r.stderr.strip()[-300:] or r.stdout.strip()[-300:])
        outer = json.loads(r.stdout[r.stdout.find("{"):])
        if outer.get("is_error"):
            raise RuntimeError(str(outer.get("result"))[:300])
        return outer.get("result", "")
    if b == "opencode":
        pf = cwd / "llm_prompt.txt"
        pf.write_text(prompt, encoding="utf-8")
        cmd = ["opencode", "run", "--archived", "-f", str(pf),
               "Follow the instructions in the attached file exactly. Reply with the JSON only."]
        if model:
            cmd[2:2] = ["-m", model]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, cwd=cwd)
        if r.returncode != 0 or "{" not in r.stdout:
            raise RuntimeError(r.stderr.strip()[-300:] or r.stdout.strip()[-300:])
        return re.sub(r"\x1b\[[0-9;]*m", "", r.stdout)
    if b == "openai":
        import urllib.request
        base = os.environ.get("S2V_LLM_BASE_URL", "").rstrip("/")
        body = json.dumps({"model": model or os.environ.get("S2V_LLM_MODEL", ""),
                           "messages": [{"role": "user", "content": prompt}], "temperature": 0.3}).encode()
        req = urllib.request.Request(f"{base}/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {os.environ.get('S2V_LLM_API_KEY', '')}"})
        res = json.loads(urllib.request.urlopen(req, timeout=900).read())
        return res["choices"][0]["message"]["content"]
    raise RuntimeError(f"unknown LLM backend {b}")


def extract_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    a, b = text.find("{"), text.rfind("}")
    return json.loads(text[a:b + 1])


def ai_pass(wd: Path, transcript: dict) -> dict | None:
    f = wd / "ai.json"
    if f.exists():
        cached = load_json(f)
        if cached.get("version") == AI_VERSION:
            return cached
    segs = transcript["segments"]
    lines = "\n".join(f"[{i}] {hms(s['start'])} {s['text']}" for i, s in enumerate(segs))
    log("asking the AI for title, hook, chapters, callouts and dead-air cuts")
    try:
        res = extract_json(llm_call(AI_PROMPT + lines, wd))
    except Exception as ex:  # AI is optional - never kill the pipeline
        log(f"AI pass failed ({str(ex)[:200]}); continuing without it")
        return None
    n = len(segs)

    def line(v):
        try:
            i = int(v)
        except (TypeError, ValueError):
            return None
        return i if 0 <= i < n else None

    def strs(v, n):
        return [str(x).strip() for x in (v if isinstance(v, list) else []) if str(x).strip()][:n]
    chapters = [{"line": line(c.get("line")), "title": str(c.get("title", "")).strip(),
                 "points": strs(c.get("points"), 3), "recap": strs(c.get("recap"), 3)}
                for c in res.get("chapters", []) if isinstance(c, dict)]
    chapters = sorted([c for c in chapters if c["line"] is not None and c["title"]], key=lambda c: c["line"])
    highlights = [{"line": line(h.get("line")), "title": str(h.get("title", "")).strip(),
                   "body": str(h.get("body") or "").strip()}
                  for h in res.get("highlights", []) if isinstance(h, dict)]
    highlights = sorted([h for h in highlights if h["line"] is not None and h["title"]], key=lambda h: h["line"])
    notes = sorted([{"line": line(nt.get("line")), "text": str(nt.get("text", "")).strip()}
                    for nt in res.get("notes", []) if isinstance(nt, dict)], key=lambda x: x["line"] or 0)
    notes = [nt for nt in notes if nt["line"] is not None and nt["text"]]
    cuts = []
    for c in res.get("cut", []):
        a, b = line(c.get("from")), line(c.get("to"))
        if a is None or b is None:
            continue
        a, b = min(a, b), max(a, b)
        cuts.append({"from": a, "to": b, "reason": str(c.get("reason", "")),
                     "start": segs[a]["start"], "end": segs[b]["end"]})
    hook = None
    h = res.get("hook") or {}
    a, b = line(h.get("from")), line(h.get("to"))
    if a is not None and b is not None and b >= a:
        hook = {"from": a, "to": b, "start": segs[a]["start"], "end": segs[b]["end"]}
    out = {"version": AI_VERSION, "title": res.get("title"), "summary": res.get("summary"),
           "hook": hook, "chapters": chapters, "highlights": highlights, "notes": notes, "cut": cuts}
    save_json(f, out)
    log(f"AI: {len(chapters)} chapters, {len(highlights)} callouts, {len(notes)} notes, hook "
        f"{'%.0fs' % (hook['end'] - hook['start']) if hook else 'none'}, {len(cuts)} cuts "
        f"({hms(sum(c['end'] - c['start'] for c in cuts))} removed)")
    return out


# -------------------------------------------------------------------- 6 edit
def subtract(segs: list[list[float]], holes: list[tuple[float, float]]) -> list[list[float]]:
    out = []
    holes = sorted(holes)
    for s, e in segs:
        pieces = [[s, e]]
        for hs, he in holes:
            nxt = []
            for a, b in pieces:
                if he <= a or hs >= b:
                    nxt.append([a, b])
                else:
                    if hs > a:
                        nxt.append([a, hs])
                    if he < b:
                        nxt.append([he, b])
            pieces = nxt
        out += pieces
    return out


def to_frames(keep, fr: float, dur: float) -> list[list[int]]:
    frames = []
    for s, e in keep:
        a, b = round(s * fr), round(min(e, dur) * fr)
        if b - a >= 3:
            if frames and a <= frames[-1][1]:
                frames[-1][1] = max(frames[-1][1], b)
            else:
                frames.append([a, b])
    return frames


def build_edit(speech, transcript, ai, fps: Fraction, dur: float, args) -> dict:
    """Cut timeline = [hook teaser] + main lecture. segments: [src_a, src_b, zoom, out_offset]
    in frames (src_b exclusive). The hook length is a multiple of the speed numerator so
    the frame-dropping speed-up stays exact across the hook/main boundary."""
    keep = [list(x) for x in speech]
    if transcript:                          # drop short noise blips with no words in them
        import bisect
        words = sorted((w["s"], w["e"]) for s in transcript["segments"] for w in s["words"])
        starts = [w[0] for w in words]

        def has_words(a, b):
            i = bisect.bisect_left(starts, a - 5)
            while i < len(words) and words[i][0] < b:
                if words[i][1] > a:
                    return True
                i += 1
            return False
        keep = [k for k in keep if k[1] - k[0] >= 1.0 or has_words(*k)]
    if ai and ai.get("cut") and not args.ai_no_cut:
        keep = subtract(keep, [(c["start"], c["end"]) for c in ai["cut"]])

    fr = float(fps)
    p = Fraction(args.speed).limit_denominator(64).numerator
    hook = []
    h = (ai or {}).get("hook") if args.hook else None
    if h:
        hs, he = h["start"] - 0.05, h["end"] + 0.15
        if he - hs > 24 and transcript:         # too long: end at the last sentence end within ~24 s
            ends = [w["e"] for s in transcript["segments"] for w in s["words"]
                    if hs + 8 <= w["e"] <= hs + 24 and re.search(r"[.?!]$", w["w"])]
            he = (max(ends) + 0.15) if ends else hs + 24
        hook = to_frames([[max(s, hs), min(e, he)] for s, e in keep if e > hs and s < he], fr, dur)
        total = sum(b - a for a, b in hook)
        excess = total % p
        while hook and excess:
            cut = min(excess, hook[-1][1] - hook[-1][0])
            hook[-1][1] -= cut
            excess -= cut
            if hook[-1][1] - hook[-1][0] <= 0:
                hook.pop()
        if sum(b - a for a, b in hook) < 4 * fr:
            hook = []
    main = to_frames(keep, fr, dur)

    segs, out_f = [], 0
    for a, b in hook:
        segs.append([a, b, 0, out_f])
        out_f += b - a
    hook_frames = out_f
    zoom_on, last_toggle = False, -1e9          # jump-cut punch-in, at most every zoom_hold s
    for i, (a, b) in enumerate(main):
        gap = (a - main[i - 1][1]) / fr if i else 0
        if args.zoom > 1.0 and i and gap >= 0.4 and (out_f - last_toggle) / fr >= args.zoom_hold:
            zoom_on, last_toggle = not zoom_on, out_f
        segs.append([a, b, 1 if zoom_on else 0, out_f])
        out_f += b - a
    return {"fps": [fps.numerator, fps.denominator], "segments": segs, "cut_frames": out_f,
            "n_hook": len(hook), "hook_frames": hook_frames}


class TimeMap:
    """Maps source seconds -> cut-timeline seconds (before speed-up) for the main part."""

    def __init__(self, edit):
        import bisect
        self._b = bisect
        self.fr = edit["fps"][0] / edit["fps"][1]
        self.segs = edit["segments"][edit.get("n_hook", 0):]
        self.starts = [s[0] / self.fr for s in self.segs]

    def to_cut_kept(self, t):
        """Cut time of source time t, or None if t was cut out."""
        i = self._b.bisect_right(self.starts, t) - 1
        if i >= 0 and t < self.segs[i][1] / self.fr:
            a, b, _, of = self.segs[i]
            return of / self.fr + (t - a / self.fr)
        return None

    def to_cut_forward(self, t):
        """Cut time of source time t; a time that was cut out maps to the next kept frame."""
        if not self.segs:
            return 0.0
        i = self._b.bisect_right(self.starts, t) - 1
        if i >= 0 and t < self.segs[i][1] / self.fr:
            a, b, _, of = self.segs[i]
            return of / self.fr + (t - a / self.fr)
        if i + 1 < len(self.segs):
            return self.segs[i + 1][3] / self.fr
        a, b, _, of = self.segs[-1]
        return (of + b - a) / self.fr


# -------------------------------------------------------------------- 7 subs
def ass_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def srt_time(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def build_captions(transcript, edit, max_chars: int, max_words: int) -> list[list[dict]]:
    """Word timings mapped onto the cut timeline (handles the duplicated hook), then
    grouped into short punchy caption chunks."""
    import bisect
    fr = edit["fps"][0] / edit["fps"][1]
    words = sorted(((w["s"] + w["e"]) / 2, w["s"], w["e"], w["w"].strip())
                   for s in transcript["segments"] for w in s["words"] if w["w"].strip())
    mids = [w[0] for w in words]
    mapped = []
    for si, (a, b, _, of) in enumerate(edit["segments"]):
        sa, sb, o = a / fr, b / fr, of / fr
        part = 0 if si < edit["n_hook"] else 1
        for m, ws, we, txt in words[bisect.bisect_left(mids, sa):bisect.bisect_left(mids, sb)]:
            s_ = o + max(ws, sa) - sa
            e_ = o + min(we, sb) - sa
            mapped.append({"t": txt, "s": s_, "e": max(e_, s_ + 0.05), "part": part})
    mapped.sort(key=lambda w: w["s"])
    caps, cur, chars = [], [], 0
    for w in mapped:
        brk = cur and (chars + 1 + len(w["t"]) > max_chars or len(cur) >= max_words
                       or w["s"] - cur[-1]["e"] > 0.5 or w["part"] != cur[-1]["part"]
                       or re.search(r"[.?!,:;]$", cur[-1]["t"]) is not None)
        if brk:
            caps.append(cur)
            cur, chars = [], 0
        cur.append(w)
        chars += len(w["t"]) + (1 if chars else 0)
    if cur:
        caps.append(cur)
    return caps


# ASS colours are &HAABBGGRR
WHITE, BLACK = "&H00FFFFFF", "&H00000000"
ACCENT = "&H0000E6FF"          # #FFE600 yellow
VIOLET = "&H00ED3A7C"          # #7C3AED


def write_ass(path: Path, caps, gfx: dict, ow: int, oh: int, speed: float, cap_band: tuple[int, int],
              bar_h: int, font: str) -> None:
    """All on-screen graphics in one ASS file (times in final-output seconds):
    word-highlight captions, title card, chapter cards, callout stickers, progress-bar ticks."""
    fs = round(oh * 0.056)
    band_top, band_bot = cap_band
    cap_mv = max(6, round(oh - band_bot + (band_bot - band_top - fs * 1.15) / 2))
    m = round(oh * 0.04)
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {ow}
PlayResY: {oh}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CapBox,{font} Black,{fs},&HFF000000,&HFF000000,&H2E0E0E10,&H00000000,0,0,0,0,100,100,0,0,3,{round(fs * 0.32)},0,2,{m},{m},{cap_mv},1
Style: Cap,{font} Black,{fs},{WHITE},{WHITE},&HFF000000,&HFF000000,0,0,0,0,100,100,0,0,1,0,0,2,{m},{m},{cap_mv},1
Style: Title,{font} Black,{round(fs * 1.45)},{WHITE},{WHITE},{BLACK},&H80000000,0,0,0,0,100,100,0,0,1,{round(fs / 7)},{round(fs / 10)},5,{ow // 9},{ow // 9},0,1
Style: TitleSub,{font} ExtraBold,{round(fs * 0.6)},{BLACK},{WHITE},{ACCENT},&H00000000,0,0,0,0,100,100,1,0,3,{round(fs * 0.22)},0,5,{ow // 9},{ow // 9},0,1
Style: ChapNo,{font} Black,{round(fs * 0.55)},{BLACK},{WHITE},{ACCENT},&H00000000,0,0,0,0,100,100,2,0,3,{round(fs * 0.2)},0,5,0,0,0,1
Style: ChapTitle,{font} Black,{round(fs * 1.2)},{WHITE},{WHITE},{VIOLET},&H90000000,0,0,0,0,100,100,0,0,3,{round(fs * 0.38)},{round(fs * 0.12)},5,{ow // 10},{ow // 10},0,1
Style: Sticker,{font} Black,{round(fs * 0.78)},{BLACK},{WHITE},{ACCENT},&H90000000,0,0,0,0,100,100,0,0,3,{round(fs * 0.26)},{round(fs * 0.1)},9,{m},{m},{m},1
Style: StickerBody,{font} ExtraBold,{round(fs * 0.5)},{WHITE},{WHITE},{VIOLET},&H90000000,0,0,0,0,100,100,0,0,3,{round(fs * 0.22)},{round(fs * 0.08)},9,{m},{m},{m},1
Style: Shape,Arial,10,{BLACK},{WHITE},{BLACK},{BLACK},0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []

    def add(layer, a, b, style, text):
        if b > a:
            ev.append(f"Dialogue: {layer},{ass_time(a)},{ass_time(b)},{style},,0,0,0,,{text}")

    pop = "\\fscx20\\fscy20\\t(0,160,\\fscx112\\fscy112)\\t(160,260,\\fscx100\\fscy100)"
    HL_ON, HL_OFF = f"{{\\c{ACCENT}}}", f"{{\\c{WHITE}}}"     # colour only: scaling breaks the pill box
    busy = [(a, b) for a, b in gfx.get("busy", [])]   # captions hide under title/chapter cards

    for ci, cap in enumerate(caps):
        cap_end = cap[-1]["e"] + 0.3
        if ci + 1 < len(caps):
            cap_end = min(cap_end, caps[ci + 1][0]["s"])
        c0 = cap[0]["s"] / speed
        if not any(a <= c0 < b for a, b in busy):
            add(0, c0, cap_end / speed, "CapBox", "{\\fad(60,0)}" + " ".join(ass_escape(x["t"]) for x in cap))
        for j, w in enumerate(cap):
            st = (w["s"] if j else cap[0]["s"]) / speed
            en = (cap[j + 1]["s"] if j + 1 < len(cap) else cap_end) / speed
            if any(a <= st < b for a, b in busy):
                continue
            if j == 0:
                head = "{\\fad(60,0)" + f"\\c{ACCENT}}}"
                txt = head + ass_escape(w["t"]) + f"{{\\c{WHITE}}}"
                rest = [ass_escape(x["t"]) for x in cap[1:]]
                add(1, st, en, "Cap", " ".join([txt] + rest))
            else:
                parts = [(HL_ON + ass_escape(x["t"]) + HL_OFF) if k == j else ass_escape(x["t"])
                         for k, x in enumerate(cap)]
                add(1, st, en, "Cap", " ".join(parts))

    # title card: dim the frame, title pops in, original stream name under it
    if gfx.get("title"):
        t, title, sub = gfx["title"]
        d = 3.6
        add(5, t, t + d, "Shape", f"{{\\an7\\pos(0,0)\\c&H120612&\\alpha&H40&\\fad(150,350)\\p1}}"
                                  f"m 0 0 l {ow} 0 {ow} {oh} 0 {oh}{{\\p0}}")
        add(6, t + 0.1, t + d, "Title", f"{{\\pos({ow // 2},{round(oh * 0.44)})\\fad(0,300){pop}}}"
                                        f"{ass_escape(title)}")
        if sub:
            add(6, t + 0.45, t + d, "TitleSub", f"{{\\pos({ow // 2},{round(oh * 0.66)})\\fad(200,300)}}"
                                                f"{ass_escape(sub)}")

    # chapter cards
    for no, total, t, name in gfx.get("chapters", []):
        d = 2.5
        add(5, t, t + d, "Shape", f"{{\\an7\\pos(0,0)\\c&H120612&\\alpha&H60&\\fad(120,300)\\p1}}"
                                  f"m 0 0 l {ow} 0 {ow} {oh} 0 {oh}{{\\p0}}")
        add(6, t, t + d, "ChapNo", f"{{\\pos({ow // 2},{round(oh * 0.36)})\\fad(120,250)}}"
                                   f"KAPITOLA {no}/{total}" if gfx.get("lang") == "cs"
            else f"{{\\pos({ow // 2},{round(oh * 0.36)})\\fad(120,250)}}CHAPTER {no}/{total}")
        add(6, t + 0.05, t + d, "ChapTitle", f"{{\\pos({ow // 2},{round(oh * 0.47)})\\fad(0,250){pop}}}"
                                             f"{ass_escape(name)}")

    # callout stickers (top-right), slightly rotated
    for t, title, body in gfx.get("stickers", []):
        d = 4.2
        org = f"\\org({ow - m},{m})"                  # rotate title + body as one group
        add(7, t, t + d, "Sticker", f"{{\\pos({ow - m},{m}){org}\\frz3\\fad(0,250){pop}}}{ass_escape(title)}")
        if body:
            add(7, t + 0.25, t + d, "StickerBody",
                f"{{\\pos({ow - m},{m + round(fs * 1.5)}){org}\\frz3\\fad(150,250)}}{ass_escape(body)}")

    # progress bar: dark track + accent fill revealed by an animated clip over the whole video
    if gfx.get("progress") and gfx.get("total"):
        T = gfx["total"]
        y0 = oh - bar_h
        rect = f"m 0 0 l {ow} 0 {ow} {bar_h} 0 {bar_h}"
        # (dark track + chapter ticks are static -> drawn by ffmpeg drawbox, much cheaper than libass)
        add(3, 0, T + 1, "Shape", f"{{\\an7\\pos(0,{y0})\\c{ACCENT}\\clip(0,{y0},0,{oh})"
                                  f"\\t(0,{int(T * 1000)},\\clip(0,{y0},{ow},{oh}))\\p1}}{rect}{{\\p0}}")
    path.write_text(hdr + "\n".join(ev) + "\n", encoding="utf-8")


def write_srt(path: Path, caps, speed: float) -> None:
    out = []
    for i, cap in enumerate(caps):
        end = cap[-1]["e"] + 0.3
        if i + 1 < len(caps):
            end = min(end, caps[i + 1][0]["s"])
        out.append(f"{i + 1}\n{srt_time(cap[0]['s'] / speed)} --> {srt_time(end / speed)}\n"
                   + " ".join(w["t"] for w in cap) + "\n")
    path.write_text("\n".join(out), encoding="utf-8")


# ------------------------------------------------------------------ 8 render
def expr_sum(terms: list[str]) -> str:
    """a+b+c+... as a balanced tree: ffmpeg's expression parser has a depth
    limit (~150), a flat sum of 1000+ cut ranges would fail to parse."""
    if not terms:
        return "0"
    if len(terms) == 1:
        return terms[0]
    mid = len(terms) // 2
    return f"({expr_sum(terms[:mid])}+{expr_sum(terms[mid:])})"


def has_encoder(name: str) -> bool:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    return re.search(rf"\s{re.escape(name)}\s", r.stdout) is not None


def has_nvenc() -> bool:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
                       capture_output=True)
    return r.returncode == 0


ISO3 = {"cs": "ces", "sk": "slk", "en": "eng", "de": "deu", "pl": "pol", "fr": "fra", "es": "spa"}


def ffprogress_secs(p: Path) -> float:
    try:
        txt = p.read_text(errors="replace")
    except OSError:
        return 0.0
    m = re.findall(r"out_time_us=(\d+)", txt)
    return int(m[-1]) / 1e6 if m else 0.0


def clean_chain(spd: Fraction, voice: dict | None = None) -> str:
    tempo, sp = [], float(spd)
    while sp > 2.0:
        tempo.append("atempo=2.0")
        sp /= 2.0
    tempo.append(f"atempo={sp:.6f}")
    if not voice:
        # (loudnorm sounds the same here but is ~30x slower than dynaudnorm)
        return ",".join(tempo) + ",highpass=f=70,afftdn=nf=-25,dynaudnorm=f=250:g=15:p=0.9:m=10"
    # clarity chain: denoise -> per-lecture EQ toward normal speech -> de-ess -> gentle compression,
    # then drop the filters' latency so lip-sync stays exact
    lat = voice["latency"]
    return (",".join(tempo) + "," + voice["chain"]
            + (f",atrim=start_sample={lat},asetpts=PTS-STARTPTS,apad=pad_len={lat}" if lat > 0 else ""))


VOICE_POST = ("deesser=i=0.35:m=0.5:f=0.5,"
              "acompressor=threshold=-24dB:ratio=3:attack=8:release=120:makeup=4dB,"
              "dynaudnorm=f=250:g=15:p=0.9:m=10")


def voice_setup(wd: Path, src: Path, dur: float) -> dict:
    """Measure the voice once per lecture (cached): EQ gains + the chain's exact latency."""
    import s2v_look as look_mod
    f = wd / "voice_eq_v1.json"
    if f.exists():
        return load_json(f)
    log("analysing voice clarity (EQ toward normal speech spectrum)")
    eq = look_mod.voice_eq(src, dur)
    chain = "highpass=f=90,afftdn=nf=-32:tn=1," + look_mod.voice_eq_filter(eq) + "," + VOICE_POST
    # latency: run 6 s of the lecture through the chain and cross-correlate with the input
    import numpy as np
    sr = 48000

    def pcm(af):
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{dur / 2:.1f}", "-t", "6", "-i", str(src), "-vn",
                            "-ac", "1", "-ar", str(sr)] + (["-af", af] if af else []) + ["-f", "s16le", "-"],
                           capture_output=True)
        return np.frombuffer(r.stdout, np.int16).astype(np.float32)
    a, b = pcm(None), pcm(chain)
    n = min(len(a), len(b))
    c = np.fft.irfft(np.fft.rfft(b[:n], 2 * n) * np.conj(np.fft.rfft(a[:n], 2 * n)))
    lag = int(np.argmax(np.abs(c[:sr // 2])))                # b delayed by `lag` samples (search 0-500 ms)
    res = {"gains": eq["gains"], "chain": chain, "latency": lag}
    save_json(f, res)
    boost = max(eq["gains"].values())
    log(f"voice EQ: up to +{boost:.0f} dB on consonants (2-6 kHz), latency {lag / sr * 1000:.0f} ms compensated")
    return res


def render(wd: Path, src: Path, pr: dict, edit: dict, look: dict, ass: Path | None, srt: Path | None,
           sfx: Path | None, meta_file: Path, out: Path, args, lang: str | None) -> None:
    """Parallel render: the cut timeline is split into video chunks rendered by
    concurrent ffmpeg processes (filter graphs are single-threaded, so this is
    what uses all CPU cores), audio renders in its own process, then everything
    is joined losslessly. Chunk borders sit on multiples of the speed-up
    numerator, so frame dropping is exact and A/V stays frame-accurate."""
    sub_lang = ISO3.get(lang or "", "und")
    fps = Fraction(*edit["fps"])
    fr = float(fps)
    ow, oh = look["ow"], look["oh"]
    spd = Fraction(args.speed).limit_denominator(64)
    p, q = spd.numerator, spd.denominator          # keep q of every p frames
    rd = wd / "render"
    shutil.rmtree(rd, ignore_errors=True)
    rd.mkdir()

    # render window in cut-timeline frames (whole video, --preview N or --clip A-B)
    total_cut = edit["cut_frames"] - edit["cut_frames"] % p
    w0, w1 = 0, total_cut
    if args.clip:
        w0 = min(total_cut, int(args.clip[0] * float(spd) * fr))
        w1 = min(total_cut, int(args.clip[1] * float(spd) * fr))
    elif args.preview:
        w1 = min(total_cut, int(args.preview * float(spd) * fr))
    w0 -= w0 % p
    w1 -= w1 % p
    if w0 and w0 < edit["hook_frames"]:
        w0 = 0
    total_cut = w1
    segs = [s for s in edit["segments"] if s[3] < total_cut]
    total_out = (w1 - w0) * q / p / fr
    out0 = w0 * q / p / fr                           # window start in final-timeline seconds
    hook_f = min(edit["hook_frames"], total_cut) if w0 == 0 else 0
    n_hook = edit["n_hook"] if hook_f else 0

    # ---- chunk plan (cut-timeline frames): hook alone, then N equal main chunks
    jobs = max(1, args.jobs)
    m0 = max(w0, edit["hook_frames"]) if w0 else hook_f
    main_f = total_cut - m0
    n_chunks = max(1, min(jobs, main_f // max(1, int(fr * 60))))
    step = -(-main_f // n_chunks)
    step += (-step) % p
    # chunk plan: [hook] + main, split at AI-notes windows (those chunks use the notes layout),
    # long normal stretches split further so all CPU cores stay busy
    def snap(t_out):
        f_ = round(t_out * float(spd) * fr)
        return f_ - f_ % p
    nwins = []
    for lay_, key_ in (("notes", "notes_windows"), ("wide", "wide_windows")):
        for a_, b_ in look.get(key_, []):
            n0, n1 = max(snap(a_), m0), min(snap(b_), total_cut)
            if n1 - n0 >= p * 30:
                nwins.append((n0, n1, lay_))
    nwins.sort()
    plan = [(0, hook_f, "normal")] if hook_f else []
    cur_f = m0
    for n0, n1, lay_ in nwins + [(total_cut, total_cut, "normal")]:
        n0 = max(n0, cur_f)
        if n0 > cur_f:
            k_ = max(1, -(-(n0 - cur_f) // step))
            st_ = -(-(n0 - cur_f) // k_)
            st_ += (-st_) % p
            for c_ in range(cur_f, n0, st_):
                plan.append((c_, min(c_ + st_, n0), "normal"))
        if n1 > n0:
            plan.append((n0, n1, lay_))
        cur_f = max(cur_f, n1)
    bounds = [c0_ for c0_, _, _ in plan] + [total_cut]

    enc = ("nvenc" if has_nvenc() else "x264") if args.encoder == "auto" else args.encoder
    # slides are mostly static text: spend bits on sharpness (spatial AQ, lower CQ)
    venc = (["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "21", "-spatial-aq", "1",
             "-b:v", "0", "-maxrate", "16M", "-bufsize", "32M"] if enc == "nvenc"
            else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-tune", "stillimage",
                  "-threads", str(max(1, (os.cpu_count() or 4) // n_chunks))])
    keep = f"gt(floor((n+1)*{q}/{p}),floor(n*{q}/{p}))"
    zooms = look["zooms"]                            # [(t0, t1, factor, ramp)] final seconds
    cw, ch, cx, cy = look["box"]
    L = look["layout"]
    card = look["style"] == "card"
    fonts = (ROOT / "fonts").as_posix()
    ass_head, ass_events = "", []
    if ass:
        def secs(s):
            h_, m_, s_ = s.split(":")
            return int(h_) * 3600 + int(m_) * 60 + float(s_)
        for ln in ass.read_text(encoding="utf-8").splitlines(keepends=True):
            if ln.startswith("Dialogue:"):
                f_ = ln.split(",", 3)
                ass_events.append((secs(f_[1]), secs(f_[2]), ln))
            elif not ass_events:
                ass_head += ln

    procs = []
    for ci, (c0, c1, lay) in enumerate(plan):
        Lc = look["layout_notes"] if lay == "notes" else L
        Ac = look["assets_notes"] if lay == "notes" else look.get("assets")
        cbox = (cw, ch, cx, cy)
        if lay == "wide":                            # whole camera frame, edge to edge
            Lc = {"fw": ow, "fh": oh, "fx": 0, "fy": 0, "radius": 0}
            cbox = (look["src_wh"][0], look["src_wh"][1], 0, 0)
        pieces = []
        for a, b, z, of in segs:
            oe = of + (b - a)
            if oe <= c0 or of >= c1:
                continue
            pieces.append((a + max(0, c0 - of), b - max(0, oe - c1)))
        x0, x1 = pieces[0][0], pieces[-1][1]
        sel = expr_sum([f"between(t,{(sa - x0 - .5) / fr:.4f},{(sb - x0 - .5) / fr:.4f})" for sa, sb in pieces])
        off = c0 * q / p / fr                        # chunk start in final timeline
        dur_out = (c1 - c0) * q / p / fr
        g = [f"[0:v]setpts=PTS-STARTPTS,select='{sel}',select='{keep}',setpts=N/FRAME_RATE/TB,"
             f"crop={cbox[0]}:{cbox[1]}:{cbox[2]}:{cbox[3]}"
             + (",split[fa][fb]" if card else f",scale={ow}:{oh}:flags=bicubic[comp]")]
        cz = [(a - off, b - off, z, r) for a, b, z, r in zooms if b > off and a < off + dur_out]
        cf = [(a - off, b - off, z, x_, y_, ra, rb) for a, b, z, x_, y_, ra, rb in look.get("focus", [])
              if b > off and a < off + dur_out]

        def zoom_to(w_, h_):                         # zoompan doubles as the (bicubic) scaler
            if not cz and not cf:
                return f"scale={w_}:{h_}:flags=bicubic"
            # focus windows: weight w(t) ramps 0->1->0; target zoom + top-left corner (normalized)
            ws = [f"clip((it-{a:.3f})/{ra:.3f},0,1)*clip(({b:.3f}-it)/{rb:.3f},0,1)" for a, b, z, x_, y_, ra, rb in cf]
            pulses = [f"{z - 1:.4f}*clip((it-{a:.3f})/{r:.3f},0,1)*clip(({b:.3f}-it)/{r:.3f},0,1)"
                      for a, b, z, r in cz]
            zf = expr_sum([f"{f[2] - 1:.4f}*{w}" for f, w in zip(cf, ws)] + pulses)
            W = expr_sum(ws)
            xf = expr_sum([f"{f[3]:.4f}*iw*{w}" for f, w in zip(cf, ws)])
            yf = expr_sum([f"{f[4]:.4f}*ih*{w}" for f, w in zip(cf, ws)])
            # outside focus windows: anchored up-left of centre (slide text is left-aligned)
            return (f"zoompan=z='1+{zf}':x='{xf}+(1-({W}))*(iw-iw/zoom)*0.3':"
                    f"y='{yf}+(1-({W}))*(ih-ih/zoom)*0.4':d=1:s={w_}x{h_}:fps={fps}")
        if card:
            # the slide content zooms inside its card; background stays put
            bw, bh = Ac["bg_w"], Ac["bg_h"]
            g.append(f"[fb]scale={bw}:{bh}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
                     f"crop={bw}:{bh},boxblur=6:2,eq=saturation=1.5[bs];[1:v]format=rgba[sh];"
                     f"[bs][sh]overlay=0:0:shortest=1,scale={ow}:{oh}:flags=fast_bilinear,setsar=1[bg];"
                     + (f"[fa]{zoom_to(Lc['fw'], Lc['fh'])},format=yuva420p[f0];[2:v]format=gray[mk];"
                        f"[f0][mk]alphamerge[fg];" if Lc["radius"] else f"[fa]{zoom_to(Lc['fw'], Lc['fh'])}[fg];")
                     + f"[bg][fg]overlay={Lc['fx']}:{Lc['fy']}:shortest=1[comp]")
        else:
            g[-1] = g[-1].replace(f",scale={ow}:{oh}:flags=bicubic[comp]", f",{zoom_to(ow, oh)}[comp]")
        g.append(f"[comp]setpts=PTS-STARTPTS+{off:.6f}/TB[t0]")
        cur = "t0"
        extra_in = []
        n_in = [(3 if Lc["radius"] else 2) if card else 1]

        def add_input(args_):
            extra_in.extend(args_)
            n_in[0] += 1
            return n_in[0] - 1

        def ease(a_):
            return f"pow(max(0,1-(t-{a_:.3f})/0.35),3)"
        # picture-in-picture b-roll on long static slides (under the cards)
        for k, pp in enumerate(look.get("pips", [])):
            a_, b_ = pp["t0"], pp["t1"]
            if b_ <= off or a_ >= off + dur_out:
                continue
            d_ = b_ - a_
            i_sh = add_input(["-loop", "1", "-framerate", str(fps), "-t", f"{d_:.3f}", "-i", pp["shadow"]])
            i_v = add_input(["-stream_loop", "-1", "-ss", f"{pp['start']:.2f}", "-t", f"{d_:.3f}", "-i", pp["clip"]])
            i_m = add_input(["-loop", "1", "-framerate", str(fps), "-t", f"{d_:.3f}", "-i", pp["mask"]])
            fade = f"fade=t=in:st={a_:.3f}:d=0.3:alpha=1,fade=t=out:st={b_ - 0.35:.3f}:d=0.35:alpha=1"
            x = f"{pp['x']}+{ow - pp['x']}*{ease(a_)}"            # slides in from the right edge
            pad = pp["pad"]
            g.append(f"[{i_sh}:v]format=yuva420p,setpts=PTS-STARTPTS+{a_:.3f}/TB,{fade}[ps{k}];"
                     f"[{cur}][ps{k}]overlay=x='{x}-{pad}':y={pp['y'] - pad}:eof_action=pass:eval=frame[pq{k}];"
                     f"[{i_v}:v]scale={pp['w']}:{pp['h']}:force_original_aspect_ratio=increase:flags=lanczos,"
                     f"crop={pp['w']}:{pp['h']},setsar=1,fps={fps},format=yuva420p,setpts=PTS-STARTPTS+{a_:.3f}/TB[pv{k}];"
                     f"[{i_m}:v]format=gray,setpts=PTS-STARTPTS+{a_:.3f}/TB[pm{k}];"
                     f"[pv{k}][pm{k}]alphamerge,{fade}[po{k}];"
                     f"[pq{k}][po{k}]overlay=x='{x}':y={pp['y']}:eof_action=pass:eval=frame[pr{k}]")
            cur = f"pr{k}"
        # graphic cards (Pillow PNGs): timed overlays with fade + eased motion
        for k, o in enumerate(look.get("overlays", [])):
            a_, b_ = o["t0"], o["t1"]
            if b_ <= off or a_ >= off + dur_out:
                continue
            i_c = add_input(["-loop", "1", "-framerate", str(fps), "-t", f"{b_ - a_:.3f}", "-i", o["png"]])
            x = f"{o['x']}+90*{ease(a_)}" if o["anim"] == "slide" else str(o["x"])
            y = f"{o['y']}+36*{ease(a_)}" if o["anim"] == "rise" else str(o["y"])
            g.append(f"[{i_c}:v]format=yuva420p,setpts=PTS-STARTPTS+{a_:.3f}/TB,"
                     f"fade=t=in:st={a_:.3f}:d=0.18:alpha=1,fade=t=out:st={b_ - 0.25:.3f}:d=0.25:alpha=1[o{k}];"
                     f"[{cur}][o{k}]overlay=x='{x}':y='{y}':eof_action=pass:eval=frame[t{k + 1}]")
            cur = f"t{k + 1}"
        post = []
        bar = look["bar_h"]
        if args.progress_bar:
            post.append(f"drawbox=x=0:y={oh - bar}:w={ow}:h={bar}:color=0x000000@0.45:t=fill")
        ticks = []
        if args.progress_bar and look.get("ticks"):
            tw = max(3, ow // 480)
            ticks = [f"drawbox=x={round(ow * tt / look['total'])}:y={oh - bar}:w={tw}:h={bar}:color=0x101010:t=fill"
                     for tt in look["ticks"]]
        if ass:
            # libass scans every event on every frame: give each chunk only its own events
            cass = rd / f"s{ci:02d}.ass"
            cass.write_text(ass_head + "".join(ln for st, en, ln in ass_events
                                               if en >= off - 1 and st <= off + dur_out + 1), encoding="utf-8")
            post.append(f"subtitles=filename='{cass.as_posix()}':fontsdir='{fonts}'")
        post += ticks + ["setpts=PTS-STARTPTS", "format=yuv420p"]
        g.append(f"[{cur}]{','.join(post)}[v]")
        gf = rd / f"v{ci:02d}.txt"
        gf.write_text(";\n".join(g) + "\n", encoding="utf-8")
        outf, prog = rd / f"v{ci:02d}.mp4", rd / f"v{ci:02d}.progress"
        ss = max(0.0, (x0 - 0.25) / fr)
        th = str(args.threads or max(1, (os.cpu_count() or 4) // max(1, min(jobs, len(plan)))))
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats", "-y",
               "-filter_threads", th, "-filter_complex_threads", th,
               "-threads", th, "-ss", f"{ss:.4f}", "-t", f"{(x1 - x0 + 2) / fr:.4f}", "-i", src]
        if card:
            cmd += ["-loop", "1", "-framerate", str(fps), "-i", Ac["shade"]]
            if Lc["radius"]:
                cmd += ["-loop", "1", "-framerate", str(fps), "-i", Ac["mask"]]
        cmd += extra_in + ["-/filter_complex", gf, "-map", "[v]", "-an", *venc, "-progress", prog, outf]
        if not args.audio_only:
            procs.append({"cmd": cmd, "out": outf, "prog": prog, "frames": c1 - c0, "name": f"video {ci + 1}"})

    # ---- audio: [hook] + main voice, SFX layered on top, optional music bed
    k = max(1, round(48000 / fps.numerator))         # exactly one audio packet per video frame
    sr_int, ns = fps.numerator * k, fps.denominator * k
    pre = f"asetpts=PTS-STARTPTS,aresample={sr_int},asetnsamples=n={ns}:p=0"
    main_segs = []
    for a, b, z, of in segs[edit["n_hook"]:]:
        lo = max(of, m0)
        hi = min(of + b - a, total_cut)
        if hi > lo:
            main_segs.append((a + lo - of, a + hi - of))
    asel = expr_sum([f"between(t,{(a - .5) / fr:.4f},{(b - .5) / fr:.4f})" for a, b in main_segs])
    inputs = [["-i", src]]
    parts = [f"[0:a]{pre},aselect='{asel}',asetpts=N/SR/TB,{clean_chain(spd, look.get('voice'))}[main]"]
    voice = "[main]"
    if n_hook:
        hs = segs[:n_hook]
        h0 = hs[0][0]
        hsel = expr_sum([f"between(t,{(a - h0 - .5) / fr:.4f},{(b - h0 - .5) / fr:.4f})" for a, b, z, of in hs])
        inputs.append(["-ss", f"{h0 / fr:.4f}", "-t", f"{(hs[-1][1] - h0 + 2) / fr:.4f}", "-i", src])
        parts.append(f"[1:a]{pre},aselect='{hsel}',asetpts=N/SR/TB,{clean_chain(spd, look.get('voice'))}[hook]")
        parts.append("[hook][main]concat=n=2:v=0:a=1[voice]")
        voice = "[voice]"
    mix = [voice]
    if sfx:
        inputs.append(["-ss", f"{out0:.4f}", "-i", sfx])
        parts.append(f"[{len(inputs) - 1}:a]aresample=48000,aformat=channel_layouts=mono[fx]")
        mix.append("[fx]")
    if args.music:
        inputs.append(["-stream_loop", "-1", "-i", args.music])
        mi = len(inputs) - 1
        parts.append(f"{voice}asplit[v1][vsc]")
        mix[0] = "[v1]"
        parts.append(f"[{mi}:a]aresample=48000,volume={args.music_volume}[mus0];"
                     f"[mus0][vsc]sidechaincompress=threshold=0.03:ratio=6:attack=30:release=600[mus]")
        mix.append("[mus]")
    if len(mix) > 1:
        parts.append(f"{''.join(mix)}amix=inputs={len(mix)}:duration=first:normalize=0[mx]")
        last = "[mx]"
    else:
        last = mix[0]
    parts.append(f"{last}alimiter=limit=0.95:level=false,aresample=48000[a]")
    agf = rd / "audio.txt"
    agf.write_text(";\n".join(parts) + "\n", encoding="utf-8")
    aout, aprog = rd / "audio.m4a", rd / "audio.progress"
    aenc = (["-c:a", "libfdk_aac", "-b:a", "160k"] if has_encoder("libfdk_aac")
            else ["-c:a", "aac", "-aac_coder", "fast", "-b:a", "160k"])   # default coder is 2.5x slower
    procs.append({"cmd": ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                          *[x for i in inputs for x in i], "-/filter_complex", agf, "-map", "[a]", *aenc,
                          "-t", f"{total_out:.4f}", "-progress", aprog, aout],
                  "out": aout, "prog": aprog, "frames": 0, "name": "audio"})

    (rd / "cmds.json").write_text(json.dumps([[str(c) for c in pi["cmd"]] for pi in procs]))
    if args.audio_only:
        log("rendering the soundtrack only (picture is reused)")
    else:
      log(f"rendering {len(plan)} video chunk(s) ({sum(1 for x in plan if x[2] == 'notes')} notes, {sum(1 for x in plan if x[2] == 'wide')} wide), {jobs} at a time "
            f"({enc}, {ow}x{oh}, {len(segs)} cuts, {len(zooms)} zooms, {hms(total_out)} output)")
    def launch(pinfo):
        # video chunks get lower CPU priority so the (small) audio job isn't starved
        nice = (lambda: os.nice(15)) if pinfo["frames"] and os.name == "posix" else None
        pinfo["p"] = subprocess.Popen([str(c) for c in pinfo["cmd"]], stderr=subprocess.PIPE, text=True,
                                      preexec_fn=nice)
    queue = [pi for pi in procs if pi["frames"]]
    for pi in procs:
        if not pi["frames"]:
            launch(pi)
    last_log, t_start = 0.0, time.time()
    while queue or any(pi["p"].poll() is None for pi in procs if "p" in pi):
        while queue and sum(1 for pi in procs if pi["frames"] and "p" in pi and pi["p"].poll() is None) < jobs:
            launch(queue.pop(0))
        time.sleep(1)
        for pi in procs:
            if "p" in pi and pi["p"].poll() is not None and "t" not in pi:
                pi["t"] = time.time() - t_start
                if args.verbose:
                    log(f"  {pi['name']} finished in {pi['t']:.0f}s")
        if time.time() - last_log > 15:
            done = sum(ffprogress_secs(pi["prog"]) for pi in procs if pi["frames"] and "p" in pi)
            log(f"  ... {min(100, 100 * done / max(total_out, 1)):.0f}%")
            last_log = time.time()
    for pi in procs:
        if pi["p"].returncode != 0:
            err = pi["p"].stderr.read()[-800:]
            log(f"{pi['name']} failed, retrying alone: {err.strip()[-300:]}")
            r = subprocess.run([str(c) for c in pi["cmd"]], capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(f"render failed ({pi['name']}): {r.stderr[-800:]}\n(try --encoder x264 or --jobs 1)")

    # ---- join (stream copy) + chapters + soft subtitle track
    if args.audio_only:                              # keep the already rendered picture (stream copy)
        vin_args = ["-i", out]
    else:
        lst = rd / "concat.txt"
        lst.write_text("".join(f"file '{pi['out'].as_posix()}'\n" for pi in procs if pi["frames"]))
        vin_args = ["-f", "concat", "-safe", "0", "-i", lst]
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *vin_args,
           "-i", aout, "-i", meta_file]
    if srt:
        cmd += ["-i", srt]
    cmd += ["-map", "0:v:0", "-map", "1:a"]
    if srt:
        cmd += ["-map", "3:s", "-c:s", "mov_text", "-metadata:s:s:0", f"language={sub_lang}"]
    cmd += ["-map_metadata", "2", "-map_chapters", "-1" if (args.clip or args.preview) else "2",
            "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", "-use_editlist", "0"]
    tmp = out.with_name(out.stem + ".part.mp4")
    cmd.append(tmp)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    errs = [ln for ln in r.stderr.splitlines() if "Application provided duration" not in ln]
    if r.returncode != 0:
        sys.exit("join failed:\n" + "\n".join(errs[-20:]))
    if errs:
        print("\n".join(errs[-10:]))
    tmp.replace(out)
    if not args.keep_temp:
        shutil.rmtree(rd, ignore_errors=True)


# ---------------------------------------------------------------------- main
def safe_name(s: str) -> str:
    s = re.sub(r'[\\/:*?"<>|\n\r\t]+', " ", s).strip()
    return re.sub(r"\s+", " ", s)[:100] or "video"


def ff_meta_escape(s: str) -> str:
    return re.sub(r"([=;#\\\n])", r"\\\1", s)


VIDEO_EXT = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}


def plan_focus_and_pip(args, wd, src, box, slides, tm, sp, final_dur, lk, cards_mod):
    """For every slide that stays up a while: zoom so its content fills the space, and on
    long static stretches slide in a picture-in-picture b-roll panel that covers no content."""
    if not slides or lk["style"] != "card":
        return [], [], []
    ow, oh, L = lk["ow"], lk["oh"], lk["layout"]
    fx, fw, fy, fh = L["fx"], L["fw"], L["fy"], L["fh"]
    cpath = wd / f"content_tl_{box[0]}x{box[1]}.json"
    if cpath.exists():
        ctl = load_json(cpath)
    else:
        log("mapping slide content over time")
        ctl = cards_mod.content_timeline(src, box)
        save_json(cpath, ctl)
    import bisect
    ct = [c[0] for c in ctl]
    changes = sorted(slides["changes"])
    blank = [(p_[0], p_[1]) for p_ in slides["periods"] if p_[2]]

    m = round(oh * 0.035)
    pw = round(ow * 0.25) // 2 * 2                       # portrait side panel
    ph = min(oh - 2 * m, round(pw * 16 / 9)) // 2 * 2
    px, py = ow - pw - m, (oh - ph) // 2
    rmax = (px - round(oh * 0.03) - fx) / fw              # content must end left of the side panel
    # landscape panels, biggest first, anchored bottom-right (above the progress bar)
    land = []
    for frac in (0.5, 0.42, 0.34, 0.26):
        w_ = round(ow * frac) // 2 * 2
        h_ = round(w_ * 9 / 16) // 2 * 2
        land.append((ow - w_ - m, oh - h_ - m - lk["bar_h"], w_, h_))

    def free(cm, geo, z, cx0, cy0):
        """Does the panel cover (almost) no slide content at this zoom?"""
        X0, Y0, w_, h_ = geo
        u0 = cx0 + (X0 - 12 - fx) / fw / z
        v0 = cy0 + (Y0 - 12 - fy) / fh / z
        u1 = cx0 + (X0 + w_ - fx) / fw / z
        v1 = cy0 + (Y0 + h_ - fy) / fh / z
        return cards_mod.grid_covered(cm, max(0, u0), max(0, v0), min(1, max(0, u1)), min(1, max(0, v1))) < 0.008

    clips = []
    bdir = Path(args.broll_dir)
    if bdir.is_dir():
        clips = sorted(str(f) for f in bdir.iterdir() if f.suffix.lower() in VIDEO_EXT)
    if not clips:
        clips = [str(cards_mod.procedural_broll(Path(args.work_dir) / "_broll_life_480x854.mp4", 480, 854))]
    durs = [max(1.0, probe(Path(c))["dur"]) for c in clips]
    # windows: 5 s grid, split at slide changes; each window uses the content shown at its END
    # (conservative: whatever appears later in the window is already accounted for)
    edges = sorted(set([round(t, 2) for t in changes] + [i * 5.0 for i in range(int(ctl[-1][0] // 5) + 2)]))
    decisions = []                                       # (o0, o1, z, cx0, cy0, geo)
    for e0, e1 in zip(edges[:-1], edges[1:]):
        if e1 - e0 < 0.5 or any(b0 <= e0 < b1 for b0, b1 in blank):
            continue
        k = bisect.bisect_right(ct, e1 - 0.3) - 1
        if k < 0 or ct[k] < e0 - 5.0:
            continue
        cm = ctl[k][1]
        if cm is None:
            continue
        o0, o1 = tm.to_cut_forward(e0) / sp, tm.to_cut_forward(e1) / sp   # cut pauses map to the next frame
        if o1 - o0 < 0.05:
            continue
        x0, y0, x1, y1 = cm["bbox"]
        bw, bh = x1 - x0, y1 - y0

        def centred(z):
            return (min(max(0.0, (x0 + x1) / 2 - 0.5 / z), 1 - 1 / z),
                    min(max(0.0, (y0 + y1) / 2 - 0.5 / z), 1 - 1 / z))
        zfit = min(1 / (bw + 0.06), 1 / (bh + 0.08), args.max_focus)
        zfit = round(zfit, 1) if zfit >= 1.15 else 1.0
        z, (cx0, cy0) = zfit, centred(zfit)
        geo = None
        if args.pip:
            zs = min((rmax - 0.03) / max(bw, 1e-3), 0.9 / max(bh + 0.04, 1e-3), args.max_focus)
            if zs >= 1.0:                                 # narrow content: zoom it left, portrait panel right
                zs = round(zs, 1) if zs >= 1.1 else 1.0
                sx = min(max(0.0, x0 - 0.03 / zs), 1 - 1 / zs)
                if (x1 - sx) * zs <= rmax + 1e-3:
                    z, cx0, cy0, geo = zs, sx, centred(zs)[1], (px, py, pw, ph)
            if geo is None:
                for g_ in land:                            # biggest landscape panel that fits
                    for zz in sorted({zfit, 1.0}, reverse=True):
                        c_ = centred(zz)
                        if free(cm, g_, zz, *c_):
                            geo, z, (cx0, cy0) = g_, zz, c_
                            break
                    if geo:
                        break
        dens = sum(r.count("1") for r in cm["grid"]) / (len(cm["grid"]) * len(cm["grid"][0]))
        decisions.append([o0, o1, z, round(cx0, 3), round(cy0, 3), geo, dens])

    def groups(key, min_len):
        out, cur = [], None
        for d in decisions:
            kv = key(d)
            if cur and kv == cur["k"] and d[0] - cur["o1"] < 0.6:
                cur["o1"] = d[1]
            else:
                if cur:
                    out.append(cur)
                cur = {"k": kv, "o0": d[0], "o1": d[1], "d": d}
        if cur:
            out.append(cur)
        return [g for g in out if g["o1"] - g["o0"] >= min_len and g["k"] is not None]

    focus = [(g["o0"] + 0.8, g["o1"] - 0.05, g["d"][2], g["d"][3], g["d"][4], 0.9, 0.5)
             for g in groups(lambda d: (d[2], d[3], d[4]) if d[2] > 1.01 else None, 8.0)]
    pips = []
    for g in groups(lambda d: d[5], args.pip_min):
        geo = g["k"]
        # let the viewer read first: more text on screen -> longer wait before b-roll
        t = g["o0"] + min(25.0, max(6.0, 5.0 + 120.0 * g["d"][6]))
        end = g["o1"] - 0.5
        while end - t >= 12:
            t1 = min(t + args.pip_max, end)
            k = len(pips)
            ci = k % len(clips)
            assets = cards_mod.pip_assets(wd / "assets", geo[2], geo[3], round(oh * 0.02))
            pips.append({"t0": t, "t1": t1, "x": geo[0], "y": geo[1], "w": geo[2], "h": geo[3],
                         "clip": clips[ci], "start": (k * 41.7) % max(1.0, durs[ci] - 1),
                         "mask": assets["mask"], "shadow": assets["shadow"], "pad": assets["pad"]})
            t = t1 + args.pip_gap
    # long stretches where no panel fits (dense slides): candidates for the AI notes panel
    notes_win = [(g["o0"], g["o1"]) for g in groups(lambda d: "dense" if d[5] is None else None, 40.0)]
    return focus, pips, notes_win


def get_broll(what: str, bdir: Path) -> None:
    """Download b-roll (e.g. gameplay) into the b-roll folder: a URL or a search phrase.
    Video only, <=1080p, first 10 minutes."""
    bdir.mkdir(parents=True, exist_ok=True)
    target = what if re.match(r"https?://", what) else f"ytsearch1:{what}"
    log(f"downloading b-roll: {target}")
    run(["yt-dlp", "--no-playlist", "--no-warnings", "-q", "--progress", "-N", "8", "-R", "50",
         "--socket-timeout", "30", "-f", "bv*[height<=1080][vcodec^=vp09]/bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080]",
         "--download-sections", "*0-600", "--merge-output-format", "mp4",
         "-o", str(bdir / "%(title).60s [%(id)s].%(ext)s"), target])
    log(f"b-roll folder: {sorted(f.name for f in bdir.iterdir())}")


def parse_clip(v: str) -> tuple[float, float]:
    def secs(x):
        sec = 0.0
        for part in x.strip().split(":"):
            sec = sec * 60 + float(part)
        return sec
    a, b = v.split("-")
    a, b = secs(a), secs(b)
    if b <= a:
        raise argparse.ArgumentTypeError("clip end must be after start")
    return a, b


def merge_zooms(jump: list, emph: list) -> list:
    """Emphasis zooms win; jump-cut zoom ranges are cut around them."""
    out = []
    for a, b, z, r in jump:
        pieces = [(a, b)]
        for ea, eb, *_ in emph:
            nxt = []
            for pa, pb in pieces:
                if eb <= pa or ea >= pb:
                    nxt.append((pa, pb))
                else:
                    if ea > pa:
                        nxt.append((pa, ea))
                    if eb < pb:
                        nxt.append((eb, pb))
            pieces = nxt
        out += [(pa, pb, z, r) for pa, pb in pieces if pb - pa > 0.3]
    return sorted(out + list(emph))


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn a long lecture/stream into an engaging YouTube-style video.")
    ap.add_argument("source", help="YouTube (or any yt-dlp supported) URL, or a local video file; "
                                   "'broll:<url or search>' downloads b-roll gameplay into ./broll")
    ap.add_argument("-o", "--out-dir", default=str(ROOT / "output"))
    ap.add_argument("--work-dir", default=str(ROOT / "work"))
    ap.add_argument("--speed", type=float, default=1.25, help="playback speed-up (pitch preserved). default 1.25")
    ap.add_argument("--min-pause", type=float, default=0.35, help="cut pauses longer than this (s). default 0.35")
    ap.add_argument("--pad", type=float, default=0.12, help="breathing room kept around speech (s). default 0.12")
    ap.add_argument("--style", choices=["card", "plain"], default="card",
                    help="card = picture as a rounded card on an animated blurred background (default); "
                         "plain = full frame")
    ap.add_argument("--out-height", type=int, default=1080, help="output height (16:9). default 1080")
    ap.add_argument("--zoom", type=float, default=1.0, help="jump-cut punch-in factor (default off)")
    ap.add_argument("--zoom-hold", type=float, default=7.0, help="min seconds between jump-cut zoom changes")
    ap.add_argument("--emph-zoom", type=float, default=1.0, help="zoom on AI callout moments (default off)")
    ap.add_argument("--max-focus", type=float, default=1.7, help="max zoom when fitting slide content. default 1.7")
    ap.add_argument("--no-pip", dest="pip", action="store_false", help="no picture-in-picture b-roll")
    ap.add_argument("--pip-min", type=float, default=20, help="min seconds of free slide space to show b-roll")
    ap.add_argument("--pip-max", type=float, default=45, help="max seconds b-roll stays on at once")
    ap.add_argument("--pip-gap", type=float, default=30, help="min seconds between b-roll appearances")
    ap.add_argument("--no-notes", dest="notes", action="store_false", help="no AI notes panel on dense slides")
    ap.add_argument("--broll-dir", default=str(ROOT / "broll"),
                    help="folder with your own b-roll/gameplay clips (default ./broll); "
                         "falls back to a built-in animation")
    ap.add_argument("--subs", choices=["burn", "soft", "off"], default="soft",
                    help="soft = selectable subtitle track only (default, keeps the slide clean); "
                         "burn = captions drawn into the picture too")
    ap.add_argument("--max-chars", type=int, default=24, help="max characters per caption chunk")
    ap.add_argument("--max-words", type=int, default=4, help="max words per caption chunk")
    ap.add_argument("--no-ai", dest="ai", action="store_false", help="skip the Claude step")
    ap.add_argument("--llm", default=os.environ.get("S2V_LLM", "auto"),
                    choices=["auto", "claude", "opencode", "openai", "none"],
                    help="AI backend (default auto: OpenAI-compatible env > claude CLI > opencode CLI)")
    ap.add_argument("--llm-model", default=os.environ.get("S2V_LLM_MODEL", ""),
                    help="model name, e.g. sonnet (claude), opencode-go/deepseek-v4.1-flash (opencode)")
    ap.add_argument("--ai-no-cut", action="store_true", help="use AI for title/chapters/callouts, never cut content")
    ap.add_argument("--chapter-card", type=float, default=6.0, help="seconds a chapter card stays on screen")
    ap.add_argument("--no-hook", dest="hook", action="store_false", help="no cold-open teaser")
    ap.add_argument("--no-sfx", dest="sfx", action="store_false", help="no whoosh/pop sound effects")
    ap.add_argument("--no-voice-eq", dest="voice", action="store_false",
                    help="skip the clarity EQ (per-lecture EQ toward a normal speech spectrum)")
    ap.add_argument("--audio-only", action="store_true",
                    help="re-render only the soundtrack and swap it into the existing output video")
    ap.add_argument("--music", default=None, help="optional background music file (looped, ducked under speech)")
    ap.add_argument("--music-volume", type=float, default=0.10)
    ap.add_argument("--asr", default="auto", choices=["auto", "hex", "whisper"],
                    help="speech-to-text: Hex app (Parakeet) if running, else faster-whisper")
    ap.add_argument("--model", default="large-v3-turbo", help="whisper model for --asr whisper")
    ap.add_argument("--lang", default=None, help="force language code (e.g. cs, en); default auto")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--height", type=int, default=720, help="max download height. default 720")
    ap.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "x264"])
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)),
                    help="parallel render processes (default: half the CPU threads, max 4)")
    ap.add_argument("--threads", type=int, default=0, help="threads per render job (default: CPUs / jobs)")
    ap.add_argument("--keep-temp", action="store_true", help="keep per-chunk render files")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--no-progress-bar", dest="progress_bar", action="store_false")
    ap.add_argument("--preview", type=float, default=0, help="only render the first N seconds of output")
    ap.add_argument("--clip", type=parse_clip, default=None,
                    help="only render this part of the finished video, e.g. 5:30-7:00 (fast iteration)")
    args = ap.parse_args()
    LLM["backend"], LLM["model"] = args.llm, args.llm_model
    if args.llm == "none":
        args.ai = False
    if args.source.startswith("broll:"):
        get_broll(args.source[6:], Path(args.broll_dir))
        return

    ensure_cuda_libs()
    import s2v_cards as cards_mod
    import s2v_look as look_mod
    work_root, out_dir = Path(args.work_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wd, src, meta = fetch(args.source, work_root, args.height)
    pr = probe(src)
    log(f"source: {pr['w']}x{pr['h']} @ {float(pr['fps']):.3f} fps, {hms(pr['dur'])}")

    # content box + slide scan run in the background while VAD/transcription work
    box, slides, scan_thread = (pr["w"], pr["h"], 0, 0), None, None
    camera = None
    if args.style == "card":
        cpath = wd / f"camera_{pr['w']}x{pr['h']}.json"
        if cpath.exists():
            camera = load_json(cpath)
        else:
            import s2v_camera
            camera = s2v_camera.detect_screen(src, pr["dur"], pr["w"], pr["h"])
            save_json(cpath, camera)
        bpath = wd / f"content_box_{pr['w']}x{pr['h']}.json"
        if camera:                                   # lecture-hall camera: the projected slide is the content
            box = tuple(camera)
            log(f"camera recording: projection screen {box[0]}x{box[1]} at {box[2]},{box[3]}")
        elif bpath.exists():
            box = tuple(load_json(bpath))
        else:
            box = look_mod.detect_content_box(src, pr["dur"], pr["w"], pr["h"])
            save_json(bpath, list(box))
    spath = wd / f"slides_v2_{pr['w']}x{pr['h']}.json"
    if spath.exists():
        slides = load_json(spath)
    else:
        import threading

        def _scan():
            nonlocal slides
            try:
                slides = cards_mod.scan_slides(src, box)
                save_json(spath, slides)
            except Exception as ex:                    # graphics degrade gracefully
                log(f"slide scan failed ({ex})")
        scan_thread = threading.Thread(target=_scan, daemon=True)
        scan_thread.start()

    audio = load_audio(wd, src)
    speech = vad(wd, audio, args.min_pause, args.pad)
    log(f"speech: {hms(sum(e - s for s, e in speech))} in {len(speech)} regions")

    need_text = args.subs != "off" or args.ai
    transcript = (transcribe(wd, audio, speech, args.model, args.lang, args.device, args.asr)
                  if need_text else None)
    del audio
    lang = (transcript or {}).get("language")

    ai = ai_pass(wd, transcript) if (args.ai and transcript) else None
    voice = voice_setup(wd, src, pr["dur"]) if args.voice else None

    edit = build_edit(speech, transcript, ai, pr["fps"], pr["dur"], args)
    save_json(wd / "edit.json", edit)
    fr = float(pr["fps"])
    sp = args.speed
    tm = TimeMap(edit)
    cut_dur = edit["cut_frames"] / fr
    final_dur = cut_dur / sp
    hook_out = edit["hook_frames"] / fr / sp          # main part starts here (final seconds)
    if edit["n_hook"]:
        log(f"cold open: {hook_out:.1f}s teaser")

    # ---- look: layout, assets
    oh = args.out_height // 2 * 2
    ow = round(oh * 16 / 9) // 2 * 2
    lk = {"voice": voice, "ow": ow, "oh": oh, "style": args.style, "bar_h": max(4, round(oh * 0.007))}
    if args.style == "card":
        lk["box"] = box
        lk["layout"] = look_mod.layout(ow, oh, box[0], box[1], 0)    # slide fills the frame height
        lk["assets"] = look_mod.make_assets(wd / "assets", ow, oh, lk["layout"])
        cap_band = (oh - round(oh * 0.17), oh - round(oh * 0.035))
    else:
        lk["box"] = (pr["w"], pr["h"], 0, 0)
        lk["layout"] = {"fw": ow, "fh": oh, "fx": 0, "fy": 0}
        cap_band = (round(oh * 0.80), oh - round(oh * 0.04))

    # ---- graphics timeline (final seconds)
    segs_tr = (transcript or {}).get("segments", [])
    chapters = []                                      # [cut_time, title]
    if ai and ai.get("chapters"):
        for c in ai["chapters"]:
            t = tm.to_cut_forward(segs_tr[c["line"]]["start"])
            if not chapters or t - chapters[-1][0] >= 20 * sp:
                chapters.append([t, c["title"], c.get("points", []), c.get("recap", [])])
        if chapters:
            chapters[0][0] = edit["hook_frames"] / fr
    title = (ai or {}).get("title") or meta.get("title") or src.stem
    if scan_thread:
        scan_thread.join()
    if slides:
        log(f"slides: {sum(1 for p_ in slides['periods'] if not p_[2] and not p_[3])} distinct, "
            f"{len(slides['changes'])} changes")
    cs = lang == "cs"
    L_ = {"lecture": "Přednáška" if cs else "Lecture", "chapter": "Kapitola" if cs else "Chapter",
          "upnext": "V této kapitole" if cs else "In this chapter", "key": "Zapamatuj si" if cs else "Key point",
          "recap": "Shrnutí" if cs else "Recap"}
    gdir = wd / "cards"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir()
    gfx = {"lang": lang, "total": final_dur, "busy": [], "progress": args.progress_bar}
    overlays, sfx_events, emph = [], [], []
    if ai:
        png = gdir / "title.png"
        cards_mod.title_card(png, ow, oh, title, meta.get("title") if meta.get("title") != title else "",
                             L_["lecture"])
        overlays.append({"t0": hook_out, "t1": hook_out + 3.6, "png": png, "x": 0, "y": 0, "anim": "rise"})
        gfx["busy"].append((hook_out, hook_out + 3.6))
        sfx_events.append((hook_out, "whoosh"))
        for i, (t, name, points, recap) in enumerate(chapters):
            to = t / sp
            if i > 0:                                   # chapter intro: number, title, what it covers
                png = gdir / f"chapter_{i + 1:02d}.png"
                cards_mod.chapter_card(png, ow, oh, i + 1, len(chapters), name, points,
                                       L_["chapter"], L_["upnext"])
                cd = args.chapter_card                     # long enough to actually read the bullets
                overlays.append({"t0": to, "t1": to + cd, "png": png, "x": 0, "y": 0, "anim": "rise"})
                gfx["busy"].append((to, to + cd))
                sfx_events.append((to, "whoosh"))
            if recap:                                   # chapter outro: what to remember
                end = chapters[i + 1][0] / sp if i + 1 < len(chapters) else final_dur
                dur = 4.5 + 1.2 * len(recap)
                r0 = max(to + 10, end - dur - 0.2)
                if end - r0 >= 4:
                    png = gdir / f"recap_{i + 1:02d}.png"
                    cards_mod.recap_card(png, ow, oh, i + 1, name, recap, L_["recap"])
                    overlays.append({"t0": r0, "t1": end - 0.2, "png": png, "x": 0, "y": 0, "anim": "rise"})
                    gfx["busy"].append((r0, end - 0.2))
                    sfx_events.append((r0, "whoosh_soft"))
        gfx["busy"].sort()
        gfx["ticks"] = [c[0] / sp for c in chapters[1:]]
    last_call = -1e9
    if ai and ai.get("highlights"):
        for k, h in enumerate(ai["highlights"]):
            to = tm.to_cut_forward(segs_tr[h["line"]]["start"]) / sp + 0.4
            for a_, b_ in gfx["busy"]:                 # collides with a full-screen card: wait for it
                if a_ - 5.0 <= to <= b_ + 0.5:
                    to = b_ + 0.6
            if to >= final_dur - 5 or to - last_call < 20:
                continue
            last_call = to
            png = gdir / f"callout_{k:02d}.png"
            w_, h_ = cards_mod.callout(png, oh, h["title"], h.get("body", ""), L_["key"])
            overlays.append({"t0": to, "t1": to + 4.6, "png": png, "x": ow - w_ - round(oh * 0.01),
                             "y": round(oh * 0.005), "anim": "slide"})
            sfx_events.append((to, "pop"))
            if args.emph_zoom > 1:
                emph.append((to - 0.1, to + 4.6, args.emph_zoom, 0.35))
    jump = []
    if args.zoom > 1:
        for a, b, z, of in edit["segments"][edit["n_hook"]:]:
            if z:
                t0, t1 = (of - .5) / fr / sp, (of + b - a - .5) / fr / sp
                if jump and abs(jump[-1][1] - t0) < 1e-3:
                    jump[-1] = (jump[-1][0], t1, args.zoom, 0.5 / fr)
                else:
                    jump.append((t0, t1, args.zoom, 0.5 / fr))
    lk["zooms"] = merge_zooms(jump, emph)
    # slide changes: quick zoom pulse + soft whoosh, so every new slide lands with energy
    pulses = []
    if slides:
        quiet = gfx["busy"] + [(o["t0"] - 1, o["t0"] + 1.5) for o in overlays if o["anim"] == "slide"]
        for c in slides["changes"]:
            ct = tm.to_cut_kept(c)
            if ct is None:
                continue
            to = ct / sp
            if any(a_ - 1.5 <= to <= b_ + 1 for a_, b_ in quiet) or (pulses and to - pulses[-1] < 6):
                continue
            pulses.append(to)
            lk["zooms"].append((to - 0.02, to + 0.55, 1.035, 0.22))   # silent: a whoosh per slide = noise
    lk["overlays"] = overlays
    lk["focus"], lk["pips"], notes_win = plan_focus_and_pip(args, wd, src, box, slides, tm, sp, final_dur, lk,
                                                            cards_mod)
    lk["wide_windows"], lk["src_wh"] = [], (pr["w"], pr["h"])
    if camera and slides:
        for p_ in slides["periods"]:
            if p_[2]:                                  # blank screen: teacher at the board / desk
                a_, b_ = tm.to_cut_forward(p_[0]) / sp, tm.to_cut_forward(p_[1]) / sp
                if b_ - a_ >= 15:
                    lk["wide_windows"].append((a_ + 0.2, b_ - 0.2))
        if lk["wide_windows"]:
            log(f"camera: {len(lk['wide_windows'])} wide shots while the screen is blank "
                f"({hms(sum(b - a for a, b in lk['wide_windows']))})")
    lk["notes_windows"] = []
    if args.notes and ai and ai.get("notes") and notes_win:
        L0 = lk["layout"]
        sN = 0.76                                          # slide shrinks to make room for the notes
        nfw, nfh = round(L0["fw"] * sN) // 2 * 2, round(L0["fh"] * sN) // 2 * 2
        mN = round(oh * 0.045)
        lk["layout_notes"] = {"fw": nfw, "fh": nfh, "fx": mN, "fy": (oh - nfh) // 2, "radius": 0}
        lk["assets_notes"] = look_mod.make_assets(wd / "assets", ow, oh, lk["layout_notes"])
        pxn = mN + nfw + round(oh * 0.035)
        pwn, phn, pyn = ow - pxn - mN, nfh, (oh - nfh) // 2
        ntimes = [(tm.to_cut_forward(segs_tr[n_["line"]]["start"]) / sp, n_["text"]) for n_ in ai["notes"]]
        pad_x = round(oh * 0.033)
        notes_ovl = []
        for a_, b_ in notes_win:
            items = [(t_, x_) for t_, x_ in ntimes if a_ + 4 <= t_ <= b_ - 4]
            if len(items) < 2:
                continue
            ws, we = max(a_ + 6, items[0][0] - 0.8), b_ - 0.3
            lk["notes_windows"].append((ws, we))
            png = gdir / f"notes_{len(lk['notes_windows']):02d}.png"
            top = cards_mod.notes_panel(png, pwn, phn, oh, "Poznámky" if cs else "Notes")
            mpan = round(40 * oh / 1080)
            notes_ovl.append({"t0": ws, "t1": we, "png": png, "x": pxn - mpan, "y": pyn - mpan, "anim": "slide"})
            sfx_events.append((ws, "whoosh_soft"))
            # stack notes; when the panel is full, start a fresh page
            pages, cur, y = [], [], top
            for t_, x_ in items:
                ipng = gdir / f"note_{len(lk['notes_windows']):02d}_{len(pages)}_{len(cur)}.png"
                h_ = cards_mod.note_item(ipng, x_, pwn - 2 * pad_x, oh)
                if cur and y + h_ > phn - pad_x:
                    pages.append(cur)
                    cur, y = [], top
                cur.append([max(t_, ws + 0.6), ipng, y])
                y += h_ + round(oh * 0.018)
            pages.append(cur)
            for pi_, page in enumerate(pages):
                p_end = pages[pi_ + 1][0][0] - 0.05 if pi_ + 1 < len(pages) else we
                for t_, ipng, y_ in page:
                    notes_ovl.append({"t0": t_, "t1": p_end, "png": ipng, "x": pxn + pad_x, "y": pyn + y_,
                                      "anim": "slide"})
                    # (no sound per note: ~70 ticks per lecture read as periodic noise)
        lk["overlays"] = notes_ovl + lk["overlays"]
        if args.verbose:
            for a_, b_ in lk["notes_windows"]:
                log(f"  notes {hms(a_)}-{hms(b_)}")
        if lk["notes_windows"]:
            log(f"AI notes panel: {len(lk['notes_windows'])} stretches, "
                f"{sum(1 for o in notes_ovl if 'note_' in o['png'].name)} notes "
                f"({hms(sum(b - a for a, b in lk['notes_windows']))})")
    if lk["focus"] or lk["pips"]:
        log(f"static slides: {len(lk['focus'])} content zooms, {len(lk['pips'])} picture-in-picture "
            f"({hms(sum(p_['t1'] - p_['t0'] for p_ in lk['pips']))})")
        if args.verbose:
            for f_ in lk["focus"]:
                log(f"  zoom {f_[2]:.2f}x {hms(f_[0])}-{hms(f_[1])}")
            for p_ in lk["pips"]:
                log(f"  pip {p_['w']}x{p_['h']} {hms(p_['t0'])}-{hms(p_['t1'])}")
    if args.verbose:
        for o in overlays:
            log(f"  card {o['png'].name} at {hms(o['t0'])}")
        log(f"  {len(pulses)} slide-change pulses")
    lk["ticks"], lk["total"] = gfx.get("ticks", []), final_dur

    base = safe_name(meta.get("title") or title)
    if args.clip:
        base += f" [clip {hms(args.clip[0])}-{hms(args.clip[1])}]".replace(":", ".")
    elif args.preview:
        base += " [preview]"
    out = out_dir / f"{base}.mp4"

    ass = srt = None
    if transcript:
        caps = build_captions(transcript, edit, args.max_chars, args.max_words)
        srt = out_dir / f"{base}.srt"
        write_srt(srt, caps, sp)
        ass = wd / "graphics.ass"
        write_ass(ass, caps if args.subs == "burn" else [], gfx, ow, oh, sp, cap_band, lk["bar_h"], "Montserrat")

    sfx = None
    if args.sfx and sfx_events:
        sfx = wd / "sfx.wav"
        look_mod.sfx_track(sfx, final_dur, sorted(sfx_events))

    # mp4 metadata + chapters (final timeline)
    mf = wd / "ffmeta.txt"
    lines = [";FFMETADATA1", f"title={ff_meta_escape(title)}"]
    if ai and ai.get("summary"):
        lines.append(f"comment={ff_meta_escape(ai['summary'])}")
    ch_out = [[0.0 if i == 0 else c[0] / sp, c[1]] for i, c in enumerate(chapters)]
    for i, (t, name) in enumerate(ch_out):
        end = ch_out[i + 1][0] if i + 1 < len(ch_out) else final_dur
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(t * 1000)}", f"END={int(end * 1000)}",
                  f"title={ff_meta_escape(name)}"]
    mf.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # a clip/preview gets no soft-subtitle track (the .srt covers the whole video)
    render(wd, src, pr, edit, lk, ass, None if (args.clip or args.preview) else srt, sfx, mf, out, args, lang)

    desc = [title, ""]
    if ai and ai.get("summary"):
        desc += [ai["summary"], ""]
    if ch_out:
        desc += [f"{hms(t)} {name}" for t, name in ch_out] + [""]
    desc.append(f"Edited automatically from {hms(pr['dur'])} -> {hms(final_dur)} "
                f"(pauses removed, {sp}x speed).")
    if meta.get("webpage_url"):
        desc.append(f"Original: {meta['webpage_url']}")
    (out_dir / f"{base}.description.txt").write_text("\n".join(desc) + "\n", encoding="utf-8")

    log(f"done: {hms(pr['dur'])} -> {hms(final_dur)}  ({100 * (1 - final_dur / pr['dur']):.0f}% shorter)")
    log(f"video: {out}")


if __name__ == "__main__":
    main()
