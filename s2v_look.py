"""Visual style helpers for stream2vid: slide detection, layout, static assets
(rounded-corner mask, drop shadow, background vignette) and synthesized SFX."""
from __future__ import annotations

import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np


def detect_content_box(src: Path, dur: float, w: int, h: int) -> tuple[int, int, int, int]:
    """Find the slide/picture area inside a capture frame (dark side bars etc.).
    Returns (cw, ch, cx, cy); full frame if nothing reliable is found."""
    votes = Counter()
    n = 12
    for i in range(n):
        t = dur * (i + 0.5) / n
        r = subprocess.run(["ffmpeg", "-hide_banner", "-ss", f"{t:.1f}", "-i", str(src), "-frames:v", "3",
                            "-vf", "cropdetect=limit=60:round=2:reset=1", "-f", "null", "-"],
                           capture_output=True, text=True)
        m = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", r.stderr)
        if m:
            votes[tuple(map(int, m[-1]))] += 1
    if not votes:
        return w, h, 0, 0
    (cw, ch, cx, cy), cnt = votes.most_common(1)[0]
    if cnt < n // 3 or cw * ch < 0.35 * w * h or (cw > 0.97 * w and ch > 0.97 * h):
        return w, h, 0, 0
    inset = 2                                         # drop anti-aliased border pixels
    return cw - 2 * inset, ch - 2 * inset, cx + inset, cy + inset


def layout(ow: int, oh: int, cw: int, ch: int, band: int) -> dict:
    """Place the content card on the output canvas, leaving `band` px at the bottom."""
    if band <= 0:                                     # fill: full height, no margins, no rounding
        s = min(ow / cw, oh / ch)
        fw, fh = int(cw * s) // 2 * 2, int(ch * s) // 2 * 2
        return {"fw": fw, "fh": fh, "fx": (ow - fw) // 2, "fy": (oh - fh) // 2, "radius": 0}
    margin = round(oh * 0.035)
    avail_w, avail_h = ow - 2 * margin, oh - band - margin * 1.3
    s = min(avail_w / cw, avail_h / ch)
    fw, fh = int(cw * s) // 2 * 2, int(ch * s) // 2 * 2
    fx = (ow - fw) // 2
    fy = max(margin, int((oh - band - fh) / 2)) // 2 * 2
    return {"fw": fw, "fh": fh, "fx": fx, "fy": fy, "radius": round(oh * 0.022)}


def _write_png(arr: np.ndarray, path: Path, pix: str) -> None:
    h, w = arr.shape[:2]
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix,
                    "-s", f"{w}x{h}", "-i", "-", str(path)], input=arr.tobytes(), check=True)


def _rounded_alpha(w: int, h: int, r: int) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    dx = np.maximum(np.maximum(r - x, x - (w - r)), 0)
    dy = np.maximum(np.maximum(r - y, y - (h - r)), 0)
    d = np.sqrt(dx * dx + dy * dy)
    return np.clip(r - d + 0.5, 0, 1)                  # 1px anti-aliased edge


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    k = int(sigma * 3)
    x = np.arange(-k, k + 1, dtype=np.float32)
    g = np.exp(-x * x / (2 * sigma * sigma))
    g /= g.sum()
    a = np.apply_along_axis(lambda m: np.convolve(m, g, mode="same"), 0, a)
    return np.apply_along_axis(lambda m: np.convolve(m, g, mode="same"), 1, a)


def make_assets(d: Path, ow: int, oh: int, L: dict) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    fw, fh, fx, fy, r = L["fw"], L["fh"], L["fx"], L["fy"], L["radius"]
    mask = d / f"mask_{fw}x{fh}_{r}.png"
    if r and not mask.exists():
        _write_png((_rounded_alpha(fw, fh, r) * 255).astype(np.uint8), mask, "gray")
    # The background is built at 1/BG_DS resolution (blurred anyway) and only then
    # upscaled, so this RGBA layer is applied to a tiny frame: nearly free.
    sw, sh = ow // BG_DS, oh // BG_DS
    shade = d / f"shade_{sw}x{sh}_{fw}x{fh}_{fx}_{fy}_v3.png"
    if not shade.exists():
        y, x = np.mgrid[0:sh, 0:sw].astype(np.float32)
        u, v = x / sw, y / sh
        nx, ny = (u - 0.5) * 2, (v - 0.5) * 2
        vign = np.clip((nx * nx + ny * ny) / 2, 0, 1)
        # diagonal gradient tint: deep violet (top-left) -> deep blue (bottom-right)
        k = np.clip((u + v) / 2, 0, 1)[..., None]
        c0, c1 = np.array([22, 22, 26], np.float32), np.array([14, 14, 17], np.float32)   # neutral graphite
        tint = c0 * (1 - k) + c1 * k
        a_tint = 0.72 + 0.23 * vign                   # mostly tint, darker toward edges
        box = np.zeros((sh, sw), np.float32)
        s = 1 / BG_DS
        off = oh * 0.014 * s
        box[int((fy + off) * s):int((fy + fh + off) * s), int(fx * s):int((fx + fw) * s)] = 1
        shadow = _blur(box, oh * 0.022 * s) * 0.85
        a = np.clip(1 - (1 - a_tint) * (1 - shadow), 0, 1)
        col = tint * (1 - shadow[..., None]) + np.array([2, 2, 6], np.float32) * shadow[..., None]
        rgba = np.zeros((sh, sw, 4), np.uint8)
        rgba[..., 0:3] = np.clip(col, 0, 255).astype(np.uint8)
        rgba[..., 3] = (a * 255).astype(np.uint8)
        _write_png(rgba, shade, "rgba")
    return {"mask": mask, "shade": shade, "bg_w": sw, "bg_h": sh}


BG_DS = 5


# ----------------------------------------------------------------------- SFX
SR = 48000


def _env(n: int, attack: float, release: float) -> np.ndarray:
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    r = np.exp(-np.maximum(t - attack, 0) / release)
    return a * r


def sfx_whoosh(dur: float = 0.55, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    noise = rng.standard_normal(n).astype(np.float32)
    t = np.arange(n) / n
    # time-varying one-pole low-pass: cutoff sweeps up then down
    fc = 300 + 5000 * np.sin(np.pi * t) ** 2
    alpha = 1 - np.exp(-2 * np.pi * fc / SR)
    out = np.empty(n, np.float32)
    acc = 0.0
    for i in range(n):
        acc += alpha[i] * (noise[i] - acc)
        out[i] = acc
    out -= np.convolve(out, np.ones(64) / 64, mode="same")      # remove rumble
    env = np.sin(np.pi * t) ** 1.6
    out *= env
    return out / (np.abs(out).max() + 1e-9)


def sfx_pop(dur: float = 0.12) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 520 + 900 * np.exp(-t * 40)
    ph = 2 * np.pi * np.cumsum(f) / SR
    out = np.sin(ph) * _env(n, 0.002, 0.035)
    return (out / np.abs(out).max()).astype(np.float32)


def sfx_track(path: Path, total: float, events: list[tuple[float, str]]) -> None:
    """Render all SFX events [(time, kind)] into one mono 48 kHz WAV."""
    n = int(total * SR) + SR
    buf = np.zeros(n, np.float32)
    whooshes = [sfx_whoosh(seed=i) for i in range(3)]
    pop = sfx_pop()
    for i, (t, kind) in enumerate(events):
        if kind == "whoosh":
            s, gain, lead = whooshes[i % 3], 0.22, 0.30   # peak lands on the event
        elif kind == "whoosh_soft":
            s, gain, lead = whooshes[i % 3], 0.10, 0.30
        elif kind == "tick":
            s, gain, lead = pop, 0.09, 0.0
        else:
            s, gain, lead = pop, 0.20, 0.0
        a = max(0, int((t - lead) * SR))
        b = min(n, a + len(s))
        buf[a:b] += s[:b - a] * gain
    pcm = (np.clip(buf, -1, 1) * 32767).astype(np.int16)
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ------------------------------------------------------------- voice clarity EQ
# Long-term average speech spectrum (1/3-octave band levels, normal effort, re 500 Hz),
# after Byrne et al. 1994 - the target a clear, well-placed mic would give.
LTASS = {125: -4, 160: -2, 200: -1, 250: 0, 315: 0, 400: 0, 500: 0, 630: -1.5, 800: -3.5,
         1000: -5, 1250: -6.5, 1600: -8, 2000: -9.5, 2500: -11, 3150: -12, 4000: -13.5,
         5000: -15, 6300: -17, 8000: -19, 10000: -21.5}


def voice_eq(src: Path, dur: float, max_boost: float = 12.0, max_cut: float = 6.0) -> dict:
    """Measure the lecture's voice spectrum (speech frames) and noise (quiet frames) and return
    per-band EQ gains that pull the voice toward LTASS. Boosts are capped where the band's
    speech-to-noise ratio is low, so hiss is not amplified into the foreground."""
    sr, N, hop = 48000, 4096, 2048
    pcs = []
    for i in range(8):                                     # 8 x 45 s spread over the lecture
        t = dur * (i + 0.5) / 8
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.1f}", "-t", "45", "-i", str(src), "-vn",
                            "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"], capture_output=True)
        pcs.append(np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768)
    x = np.concatenate(pcs)
    win = np.hanning(N).astype(np.float32)
    fr = np.lib.stride_tricks.sliding_window_view(x, N)[::hop] * win
    S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(N, 1 / sr)
    e = 10 * np.log10(fr.std(1) + 1e-9)
    sp = S[e > np.percentile(e, 60)].mean(0)
    nz = S[e < np.percentile(e, 12)].mean(0)
    bands = sorted(LTASS)
    lv, sn = {}, {}
    for c in bands:
        m = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        lv[c] = 10 * np.log10(sp[m].sum() + 1e-20)
        sn[c] = lv[c] - 10 * np.log10(nz[m].sum() + 1e-20)
    ref = np.mean([lv[c] for c in (315, 400, 500, 630, 800)])
    gains = {}
    for c in bands:
        g = LTASS[c] - (lv[c] - ref)
        g = min(g, max_boost, max(0.0, sn[c] - 14))        # keep noise >= 14 dB under the voice
        if c < 400:
            g = min(g, 0.0)                                 # never boost lows: boom hurts clarity
        gains[c] = max(-max_cut, g)
    # smooth across neighbouring bands (no peaky EQ), keep everything below 160 Hz untouched-ish
    gv = np.array([gains[c] for c in bands])
    gv = np.convolve(np.pad(gv, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    gains = {c: round(float(g), 1) for c, g in zip(bands, gv)}
    return {"gains": gains, "snr": {c: round(float(v), 1) for c, v in sn.items()},
            "measured": {c: round(float(lv[c] - ref), 1) for c in bands}}


def voice_eq_filter(eq: dict) -> str:
    """ffmpeg firequalizer (linear-phase FIR, latency-compensated) from voice_eq gains."""
    g = eq["gains"]
    pts = [(20, g[125] * 0.5)] + sorted(g.items()) + [(14000, min(g[10000], 0)), (20000, -12)]
    entries = ";".join(f"entry({int(fq)},{db:.1f})" for fq, db in pts)
    return f"firequalizer=gain_entry='{entries}':gain='gain_interpolate(f)'"
