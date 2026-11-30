"""Camera-recording support: find the projection screen in a lecture-hall shot, and track
the teacher (motion outside the screen) for an auto-framing facecam."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def _frames(src: Path, fps: float, w: int, h: int, start: float = 0, dur: float | None = None,
            pix: str = "gray") -> np.ndarray:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.2f}"]
    cmd += ["-i", str(src)]
    if dur:
        cmd += ["-t", f"{dur:.2f}"]
    cmd += ["-vf", f"fps={fps},scale={w}:{h}:flags=area,format={pix}", "-f", "rawvideo", "-"]
    p = subprocess.run(cmd, capture_output=True, check=True)
    ch = 3 if pix == "rgb24" else 1
    a = np.frombuffer(p.stdout, np.uint8)
    return a.reshape(-1, h, w, ch) if ch == 3 else a.reshape(-1, h, w)


def detect_screen(src: Path, dur: float, W: int, H: int) -> tuple | None:
    """Projection screen = the big bright rectangle that stays bright most of the time.
    Returns (cw, ch, cx, cy) in source pixels, or None if this is not a hall camera shot."""
    w, h = 320, 180
    samples = []
    for i in range(16):
        t = dur * (i + 0.5) / 16
        f = _frames(src, 1, w, h, start=t, dur=1.0, pix="rgb24")
        if len(f):
            samples.append(f[0])
    if len(samples) < 4:
        return None
    med = np.median(np.stack(samples).astype(np.float32), axis=0)
    mx = med.max(2)
    cool = med[..., 2] - med[..., 0]                  # blue minus red
    # projection screen: much cooler (bluer/greyer) than the hall around it, and not dark -
    # works whatever the camera exposure (walls, wood, people are warmer)
    # Otsu split of the blue-red values into a warm (hall) and a cool (screen) cluster
    hist, edges = np.histogram(cool, bins=128)
    mids = (edges[:-1] + edges[1:]) / 2
    best, thr = -1, 0.0
    for i in range(1, 127):
        w0, w1 = hist[:i].sum(), hist[i:].sum()
        if w0 == 0 or w1 == 0:
            continue
        m0, m1 = (hist[:i] * mids[:i]).sum() / w0, (hist[i:] * mids[i:]).sum() / w1
        v = w0 * w1 * (m0 - m1) ** 2
        if v > best:
            best, thr = v, mids[i]
    if best <= 0 or thr - np.percentile(cool, 5) < 15:  # no warm/cool contrast -> not a hall shot
        return None
    bright = (cool > thr) & (mx > 80)
    cols = np.where(bright.mean(0) > 0.45)[0]
    if len(cols) < w * 0.2:
        return None
    # longest contiguous column run
    runs = np.split(cols, np.where(np.diff(cols) > 2)[0] + 1)
    c = max(runs, key=len)
    rows = np.where(bright[:, c[0]:c[-1] + 1].mean(1) > 0.6)[0]
    if len(rows) < h * 0.2:
        return None
    rr = np.split(rows, np.where(np.diff(rows) > 2)[0] + 1)
    r = max(rr, key=len)
    x0, x1, y0, y1 = c[0], c[-1] + 1, r[0], r[-1] + 1
    area = (x1 - x0) * (y1 - y0) / (w * h)
    if not 0.15 <= area <= 0.75:                     # whole frame -> slide capture, not a camera
        return None
    outside = np.ones((h, w), bool)
    outside[y0:y1, x0:x1] = False
    if (mx[outside] > 60).mean() < 0.6:              # surroundings are dark bars, not a lit hall
        return None
    # the projected image can be narrower than the screen (4:3 slide on a 16:10 screen):
    # keep the columns/rows that are clearly brighter than the unlit screen margins
    lo = np.percentile(np.stack(samples).astype(np.float32), 25, axis=0).mean(2)   # margins are dark whenever slides show
    colm = lo[y0:y1, x0:x1].mean(0)
    cc = np.where(colm > colm.min() + 0.6 * (colm.max() - colm.min()))[0]
    if len(cc) > (x1 - x0) * 0.5:
        x0, x1 = x0 + cc[0], x0 + cc[-1] + 1
    sx, sy = W / w, H / h
    pad = 2
    cx, cy = int((x0 + pad) * sx) // 2 * 2, int((y0 + pad) * sy) // 2 * 2
    cw, ch = int((x1 - x0 - 2 * pad) * sx) // 2 * 2, int((y1 - y0 - 2 * pad) * sy) // 2 * 2
    return cw, ch, cx, cy


def track_teacher(src: Path, W: int, H: int, screen: tuple, fps: float = 2.0) -> list:
    """[[t, x_center, y_center]] of the teacher, smoothed. The teacher = the strongest
    column of motion in the band from the lower part of the screen down to just above the
    audience edge; scattered motion (heads at the frame edge, noise) is ignored."""
    w, h = 192, 108
    a = _frames(src, fps, w, h).astype(np.float32)
    sx, sy = w / W, h / H
    cw, ch, cx, cy = screen
    zone = np.zeros((h, w), bool)
    y0 = int((cy + ch * 0.35) * sy)
    zone[y0:int(h * 0.93), int(w * 0.03):int(w * 0.97)] = True
    kern = np.ones(15) / 15
    out, last = [], (W * 0.3, (cy + ch) * 1.0 + 40)
    for i in range(1, len(a)):
        d = np.abs(a[i] - a[i - 1])
        d[(d < 14) | ~zone] = 0
        prof = np.convolve(d.sum(0), kern, mode="same")
        j = int(prof.argmax())
        if prof[j] > 60:
            cols = slice(max(0, j - 10), j + 11)
            rows = d[:, cols].sum(1)
            if rows.sum() > 0:
                yc = (rows * np.arange(h)).sum() / rows.sum()
                last = (j / sx, yc / sy)
        out.append([i / fps, last[0], last[1]])
    if not out:
        return []
    arr = np.array(out)
    k = 9                                             # median smoothing (~9 s window)
    for col_i in (1, 2):
        col = arr[:, col_i].copy()
        arr[:, col_i] = [np.median(col[max(0, i - k):i + k + 1]) for i in range(len(col))]
    return arr.round(1).tolist()
