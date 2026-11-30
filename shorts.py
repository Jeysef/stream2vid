#!/usr/bin/env python3
"""shorts.py - EXPERIMENT: cut a processed lecture into hyped vertical Shorts.

Reuses the cache of a normal stream2vid run (work/<id>/: source, transcript, slide maps,
broll/). For each moment Claude picks:
  top    = the slide, cropped & zoomed to its content, punch-zooming every ~2 s
  bottom = gameplay b-roll
  seam   = giant 1-3 word captions, pop animation
  start  = hype hook banner + sub-bass hit; swoosh only on the swipe between clips
Usage:  ./shorts <youtube-url | work-id> [-n 3] [--speed 1.3]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import stream2vid as S  # noqa: E402  (helpers: log, run, probe, hms, expr_sum, ...)
import s2v_look as LOOK  # noqa: E402
import s2v_cards as CARDS  # noqa: E402

OW, OH = 1080, 1920
YEL, GRN = "&H0000E6FF", "&H0047FF5B"

PROMPT = """You are a viral YouTube Shorts editor for students. From this university lecture transcript pick the {n} most clip-worthy moments for Shorts.
Each moment: 35-70 seconds of speech, self-contained (makes sense alone), with a strong payoff - a surprising fact, an attack/danger, a vivid example, a "this is why" explanation, or an exam-critical point. Not greetings or organisation.
Return ONLY JSON, no prose:
{{"shorts": [{{"from": <line>, "to": <line, inclusive>, "hook": "<hype hook, max 6 words, lecture's language, makes you NEED to watch>", "title": "<Shorts title, max 60 chars, lecture's language>"}}]}}

TRANSCRIPT ([line] start-time text):
"""


def pick_moments(wd: Path, tr: dict, n: int) -> list:
    f = wd / f"shorts_ai_{n}.json"
    if f.exists():
        return S.load_json(f)
    segs = tr["segments"]
    lines = "\n".join(f"[{i}] {S.hms(s['start'])} {s['text']}" for i, s in enumerate(segs))
    S.log(f"asking the AI for {n} Shorts moments")
    try:
        res = S.extract_json(S.llm_call(PROMPT.format(n=n) + lines, wd))
    except Exception as ex:
        S.log(f"AI unavailable ({str(ex)[:80]}); using the main run's hook + highlights")
        return moments_from_main_ai(wd, tr, n)
    out = []
    for m in res.get("shorts", []):
        a, b = int(m["from"]), int(m["to"])
        a, b = max(0, min(a, b)), min(len(segs) - 1, max(a, b))
        out.append({"start": segs[a]["start"], "end": segs[b]["end"], "hook": m["hook"].strip(),
                    "title": m.get("title", "").strip()})
    S.save_json(f, out)
    return out


def moments_from_main_ai(wd: Path, tr: dict, n: int) -> list:
    """No Claude call needed: the main pipeline's ai.json already has the cold-open hook and
    the key-takeaway highlights. Each becomes a ~45 s clip ending on a sentence boundary."""
    ai = S.load_json(wd / "ai.json")
    segs = tr["segments"]
    cands = []
    if ai.get("hook"):
        h = ai["hook"]
        cands.append((segs[h["from"]]["start"], ai.get("title") or "", ai.get("title") or ""))
    for hl in ai.get("highlights", []):
        st = segs[max(0, hl["line"] - 2)]["start"]            # a little context before the point
        cands.append((st, hl["title"], f"{hl['title']} - {hl.get('body', '')}".strip(" -")))
    out, used = [], []
    for st, hook, title in cands:
        if any(abs(st - u) < 120 for u in used):
            continue
        end = st + 45
        ends = [s_["end"] for s_ in segs if st + 30 <= s_["end"] <= st + 60]
        if ends:
            end = min(ends, key=lambda e: abs(e - (st + 45)))
        out.append({"start": st, "end": end, "hook": hook, "title": title})
        used.append(st)
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------------ sound design
SR = 48000


def boom(d=0.9):
    t = np.arange(int(d * SR)) / SR
    f = 38 + 70 * np.exp(-t * 9)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4.5)
    x += 0.25 * np.random.default_rng(3).standard_normal(len(t)) * np.exp(-t * 40)   # transient
    return (x / np.abs(x).max()).astype(np.float32)


def sfx_wav(path: Path, total: float, events: list) -> None:
    n = int((total + 1) * SR)
    buf = np.zeros(n, np.float32)
    wh = [LOOK.sfx_whoosh(dur=0.35, seed=i) for i in range(4)]
    bm, pop = boom(), LOOK.sfx_pop()
    for i, (t, kind) in enumerate(events):
        s, g, lead = {"boom": (bm, 0.55, 0.0), "pop": (pop, 0.22, 0.0)}.get(kind, (wh[i % 4], 0.16, 0.18))
        a = max(0, int((t - lead) * SR))
        b = min(n, a + len(s))
        buf[a:b] += s[:b - a] * g
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(buf, -1, 1) * 32767).astype(np.int16).tobytes())


# ------------------------------------------------------------------ captions
def ass_file(path: Path, words: list, hook: str, total: float, top_h: int) -> None:
    fs = 118
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OW}
PlayResY: {OH}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Montserrat Black,{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,0,0,0,0,100,100,1,0,1,13,7,5,40,40,0,1
Style: Hook,Montserrat Black,96,&H00000000,&H00FFFFFF,{YEL},&H90000000,0,0,0,0,100,100,0,0,3,26,10,8,70,70,120,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    t = S.ass_time
    # hook banner: slams in, wobbles, stays ~3 s
    ev.append(f"Dialogue: 2,{t(0.05)},{t(3.2)},Hook,,0,0,0,,{{\\frz-3\\fscx40\\fscy40\\t(0,130,\\fscx118\\fscy118)"
              f"\\t(130,230,\\fscx100\\fscy100)\\t(1500,1700,\\frz2)\\fad(0,200)}}{S.ass_escape(hook.upper())}")
    # 1-3 word chunks, uppercase, alternating highlight colour, pop-in
    chunks, cur = [], []
    for w in words:
        if cur and (len(cur) >= 3 or len(" ".join(x["t"] for x in cur + [w])) > 16 or w["s"] - cur[-1]["e"] > 0.35):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    y = top_h + 10
    for ci, ch in enumerate(chunks):
        end = chunks[ci + 1][0]["s"] if ci + 1 < len(chunks) else ch[-1]["e"] + 0.4
        col = YEL if ci % 2 == 0 else GRN
        for j, w in enumerate(ch):
            a = w["s"] if j else ch[0]["s"]
            b = ch[j + 1]["s"] if j + 1 < len(ch) else end
            if b <= a:
                continue
            parts = [(f"{{\\c{col}}}" + S.ass_escape(x["t"].upper()) + "{\\c&H00FFFFFF&}") if k == j
                     else S.ass_escape(x["t"].upper()) for k, x in enumerate(ch)]
            anim = "\\fscx65\\fscy65\\t(0,70,\\fscx112\\fscy112)\\t(70,140,\\fscx100\\fscy100)" if j == 0 else ""
            ev.append(f"Dialogue: 1,{t(a)},{t(b)},Cap,,0,0,0,,{{\\pos({OW // 2},{y}){anim}}}{' '.join(parts)}")
    path.write_text(hdr + "\n".join(ev) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ one short
def make_short(k: int, m: dict, wd: Path, src: Path, tr: dict, box, ctl, broll: list, args, out_dir: Path):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    pr = S.probe(src)
    fps = pr["fps"]
    fr = float(fps)
    spd = Fraction(args.speed).limit_denominator(64)
    p, q = spd.numerator, spd.denominator
    a0, a1 = m["start"] - 0.15, m["end"] + 0.25

    # tight cut: pauses > 0.2 s go
    audio = np.fromfile(wd / "audio16k.s16", dtype=np.int16)[int(a0 * 16000):int(a1 * 16000)].astype(np.float32) / 32768
    ts = get_speech_timestamps(audio, VadOptions(threshold=0.5, min_speech_duration_ms=120,
                                                 min_silence_duration_ms=200, speech_pad_ms=70))
    keep = S.to_frames([[a0 + x["start"] / 16000, a0 + x["end"] / 16000] for x in ts], fr, pr["dur"])
    tot = sum(b - a for a, b in keep)
    tot -= tot % p
    trimmed, acc = [], 0
    for a, b in keep:                               # trim to a multiple of the speed numerator
        if acc >= tot:
            break
        b = min(b, a + tot - acc)
        trimmed.append((a, b))
        acc += b - a
    keep = trimmed
    total = tot * q / p / fr
    x0 = keep[0][0]
    offs, o = [], 0
    for a, b in keep:
        offs.append(o)
        o += b - a

    # word timings -> short timeline
    words = []
    for s in tr["segments"]:
        for w in s["words"]:
            mid = (w["s"] + w["e"]) / 2
            for (a, b), of in zip(keep, offs):
                if a / fr <= mid < b / fr:
                    st = (of + max(w["s"] * fr, a) - a) / fr * q / p
                    en = (of + min(w["e"] * fr, b) - a) / fr * q / p
                    words.append({"t": w["w"].strip(), "s": st, "e": max(en, st + 0.06)})
    words = [w for w in words if w["t"]]

    # slide region: union of content in this stretch, cropped to the top area's aspect
    cw, ch, cx, cy = box
    ct = [c for c in ctl if a0 - 5 <= c[0] <= a1 and c[1]]
    if ct:
        bx = [min(c[1]["bbox"][0] for c in ct), min(c[1]["bbox"][1] for c in ct),
              max(c[1]["bbox"][2] for c in ct), max(c[1]["bbox"][3] for c in ct)]
    else:
        bx = [0.05, 0.15, 0.95, 0.9]
    bx[1] = max(0.0, bx[1] - 0.14)                  # keep the slide title in view (it is left-aligned)
    bx[0] = min(bx[0], 0.02)
    # top area height follows the content's shape: wide & short content -> more gameplay
    c_asp = ((bx[2] - bx[0]) * cw * 1.06) / ((bx[3] - bx[1]) * ch * 1.06)
    top_h = int(min(1000, max(640, OW / c_asp))) // 2 * 2
    asp = OW / top_h
    rw = (bx[2] - bx[0]) * cw * 1.06
    rh = (bx[3] - bx[1]) * ch * 1.06
    if rw / rh < asp:
        rw = rh * asp
    else:
        rh = rw / asp
    if rh > ch:
        rh, rw = ch, ch * asp
    if rw > cw:
        rw, rh = cw, cw / asp
    rcx = cx + (bx[0] + bx[2]) / 2 * cw
    rcy = cy + (bx[1] + bx[3]) / 2 * ch
    rx = int(min(max(cx, rcx - rw / 2), cx + cw - rw)) // 2 * 2
    ry = int(min(max(cy, rcy - rh / 2), cy + ch - rh)) // 2 * 2
    rw, rh = int(rw) // 2 * 2, int(rh) // 2 * 2

    # punch zooms: hard toggle every ~2.1 s, alternating anchor; whoosh on each
    zs, events, t = [], [(0.0, "boom")], 3.3
    zon = False
    while t < total - 1:
        zon = not zon
        if zon:
            zs.append((t, min(t + 2.1, total), 1.16 if len(zs) % 2 else 1.1, (0.0, 0.3, 0.15)[len(zs) % 3]))
        t += 2.1                                    # (punches are silent: a whoosh every 2 s is noise)
    zexpr = S.expr_sum([f"{z - 1:.3f}*between(it,{a:.3f},{b:.3f})" for a, b, z, _ in zs])
    xexpr = S.expr_sum([f"{ax:.2f}*between(it,{a:.3f},{b:.3f})" for a, b, z, ax in zs])
    wexpr = S.expr_sum([f"between(it,{a:.3f},{b:.3f})" for a, b, z, ax in zs])
    sel = S.expr_sum([f"between(t,{(a - x0 - .5) / fr:.4f},{(b - x0 - .5) / fr:.4f})" for a, b in keep])
    keepx = f"gt(floor((n+1)*{q}/{p}),floor(n*{q}/{p}))"
    k_ = max(1, round(48000 / fps.numerator))
    sr_int, ns = fps.numerator * k_, fps.denominator * k_

    tag = f"short{k + 1}"
    td = wd / "shorts"
    td.mkdir(exist_ok=True)
    ass = td / f"{tag}.ass"
    ass_file(ass, words, m["hook"], total, top_h)
    sfx = td / f"{tag}_sfx.wav"
    sfx_wav(sfx, total, events)
    bclip = broll[k % len(broll)]
    bstart = (k * 97.3 + 20) % max(1, S.probe(Path(bclip))["dur"] - total - 2)
    tempo = f"atempo={float(spd):.4f}" if float(spd) <= 2 else f"atempo=2,atempo={float(spd) / 2:.4f}"
    graph = (f"[0:v]setpts=PTS-STARTPTS,select='{sel}',select='{keepx}',setpts=N/FRAME_RATE/TB,"
             f"crop={rw}:{rh}:{rx}:{ry},zoompan=z='1+{zexpr}':x='(iw-iw/zoom)*(({xexpr})+0.5*(1-({wexpr})))':"
             f"y='(ih-ih/zoom)*0.35':d=1:s={OW}x{top_h}:fps={fps},eq=contrast=1.06:saturation=1.15[top];"
             f"[1:v]scale={OW}:{OH - top_h}:force_original_aspect_ratio=increase:flags=lanczos,crop={OW}:{OH - top_h},"
             f"fps={fps},setsar=1,eq=saturation=1.2[bot];"
             f"[top][bot]vstack,drawbox=x=0:y={top_h - 3}:w={OW}:h=6:color=0xFFE600:t=fill,"
             f"subtitles=filename='{ass.as_posix()}':fontsdir='{(ROOT / 'fonts').as_posix()}'[vs];"
             f"[3:v]format=rgba[ui];[vs][ui]overlay=0:0:shortest=1,"
             f"drawbox=x=0:y={OH - 8}:w={OW}:h=8:color=white@0.35:t=fill[vu];"
             f"color=c=0xFF2D55:s={OW}x8:r={fps}[pb];"
             f"[vu][pb]overlay=x='-W+W*t/{total:.3f}':y={OH - 8}:shortest=1,format=yuv420p[v];"
             f"[0:a]asetpts=PTS-STARTPTS,aresample={sr_int},asetnsamples=n={ns}:p=0,aselect='{sel}',asetpts=N/SR/TB,"
             f"{tempo},highpass=f=80,afftdn=nf=-25,dynaudnorm=f=150:g=9:p=0.95:m=20,acompressor=threshold=0.1:ratio=4,"
             f"aresample=48000[voice];[2:a]aresample=48000[fx];[voice][fx]amix=inputs=2:duration=first:normalize=0,"
             f"alimiter=limit=0.97[a]")
    ui = td / f"{tag}_ui.png"
    CARDS.shorts_ui(ui, m["title"] or m["hook"], f"{12 + 17 * k}K", f"{1 + k},{(3 * k + 2) % 10}K",
                    "Sdílet", "@stream2vid", "Odebírat")
    gf = td / f"{tag}.txt"
    gf.write_text(graph)
    seg = td / f"{tag}.mkv"
    S.log(f"short {k + 1}: {S.hms(m['start'])}-{S.hms(m['end'])} -> {total:.0f}s  \"{m['hook']}\"")
    S.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{x0 / fr - 0.0:.4f}", "-t", f"{(keep[-1][1] - x0) / fr + 1:.3f}", "-i", src,
           "-ss", f"{bstart:.2f}", "-t", f"{total + 1:.2f}", "-i", bclip, "-i", sfx,
           "-loop", "1", "-framerate", str(fps), "-t", f"{total + 1:.2f}", "-i", ui,
           "-/filter_complex", gf, "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p",
           "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", seg])
    return seg, total


def main():
    ap = argparse.ArgumentParser(description="Experiment: hyped vertical Shorts from a processed lecture")
    ap.add_argument("source", help="the lecture URL (or work id) already processed by stream2vid")
    ap.add_argument("-n", type=int, default=3, help="number of Shorts")
    ap.add_argument("--speed", type=float, default=1.3)
    ap.add_argument("--llm", default=__import__("os").environ.get("S2V_LLM", "auto"),
                    choices=["auto", "claude", "opencode", "openai", "none"])
    ap.add_argument("--llm-model", default=__import__("os").environ.get("S2V_LLM_MODEL", ""))
    args = ap.parse_args()
    S.LLM["backend"], S.LLM["model"] = args.llm, args.llm_model
    m = re.search(r"(?:v=|youtu\.be/|/live/|/shorts/)([\w-]{11})", args.source)
    wd = ROOT / "work" / (m.group(1) if m else args.source)
    src = wd / "source.mp4"
    if not src.exists():
        sys.exit(f"run ./stream2vid on it first ({wd} has no source.mp4)")
    pr = S.probe(src)
    tr = S.load_json(wd / "transcript_hex.json")
    cam = wd / f"camera_{pr['w']}x{pr['h']}.json"           # hall camera: the projected slide
    cam = S.load_json(cam) if cam.exists() else None
    box = tuple(cam) if cam else tuple(S.load_json(wd / f"content_box_{pr['w']}x{pr['h']}.json"))
    ctl = S.load_json(wd / f"content_tl_{box[0]}x{box[1]}.json")
    broll = sorted(str(f) for f in (ROOT / "broll").iterdir() if f.suffix.lower() in S.VIDEO_EXT) or \
        [str(ROOT / "work" / "_broll_life_480x854.mp4")]
    out_dir = ROOT / "output" / "shorts"
    out_dir.mkdir(parents=True, exist_ok=True)
    moments = pick_moments(wd, tr, args.n)
    segs = [make_short(k, mo, wd, src, tr, box, ctl, broll, args, out_dir) for k, mo in enumerate(moments)]
    out = out_dir / f"Shorts feed - {S.safe_name(S.load_json(wd / 'info.json').get('title', wd.name))}.mp4"
    feed(segs, out, wd / "shorts")
    S.log(f"feed: {out}")


def feed(segs: list, out: Path, td: Path, T: float = 0.42) -> None:
    """Join the Shorts like a feed: each clip swipes up to reveal the next (+ swoosh)."""
    ins, vg, ag = [], [], []
    for i, (seg, d) in enumerate(segs):
        ins += ["-i", seg]
    cur_v, cur_a, acc = "[0:v]", "[0:a]", segs[0][1]
    events = []
    for i in range(1, len(segs)):
        off = acc - T
        vg.append(f"{cur_v}[{i}:v]xfade=transition=slideup:duration={T}:offset={off:.3f}[x{i}]")
        ag.append(f"{cur_a}[{i}:a]acrossfade=d={T}:c1=tri:c2=tri[y{i}]")
        cur_v, cur_a = f"[x{i}]", f"[y{i}]"
        events.append((off + 0.05, "whoosh"))
        acc = off + segs[i][1]
    sfx = td / "feed_sfx.wav"
    sfx_wav(sfx, acc, events)
    ins += ["-i", sfx]
    graph = ";".join(vg + ag + [f"[{len(segs)}:a]aresample=48000,aformat=channel_layouts=stereo[fx]",
                                f"{cur_a}[fx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.97[a]"])
    gf = td / "feed.txt"
    gf.write_text(graph)
    S.log(f"assembling {len(segs)} Shorts into one feed ({acc:.0f}s)")
    S.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *ins, "-/filter_complex", gf,
           "-map", cur_v, "-map", "[a]",
           # plain software H.264 High@4.2, no edit list: plays everywhere (VLC, phones, browsers)
           "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-profile:v", "high", "-level", "4.2",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
           "-movflags", "+faststart", "-use_editlist", "0", out])


if __name__ == "__main__":
    main()
