"""Slide detection + modern graphic cards (title card, chapter cards, callouts),
rendered with Pillow as RGBA overlays. One design language: dark glass panels,
rounded corners, Montserrat, one yellow accent, no clip-art."""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path(__file__).resolve().parent / "fonts"
ACCENT = (255, 230, 0)
WHITE = (255, 255, 255)
MUTED = (176, 176, 182)
GLASS = (12, 12, 14)


def font(size: int, weight: str = "Black") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"Montserrat-{weight}.ttf"), size)


# ------------------------------------------------------------ slide detection
def scan_slides(src: Path, box, fps: int = 5) -> dict:
    """Detect slide changes in the content area. Returns source-time changes and
    stable periods [start, end] (each period = one slide state)."""
    cw, ch, cx, cy = box
    W, H = 96, 64
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf",
                        f"fps={fps},crop={cw}:{ch}:{cx}:{cy},scale={W}:{H}:flags=area,format=gray",
                        "-f", "rawvideo", "-"], capture_output=True, check=True)
    a = np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W).astype(np.float32)
    # a real slide change: the screen differs across ~1 s AND is stable afterwards
    # (someone walking in front of a projected slide is not stable)
    k = fps // 2 + 1
    n = len(a)
    diff = np.zeros(max(0, n - 1), np.float32)
    for i in range(k, n - 2 * k):
        if np.abs(a[i + k] - a[i - k]).mean() > 5.0 and np.abs(a[i + 2 * k] - a[i + k]).mean() < 2.5:
            diff[i] = 10.0
    idx = np.where(diff > 5.0)[0]
    changes = []
    for i in idx:                                    # merge bursts (transitions, builds) within 1 s
        if not changes or i - changes[-1] > fps:
            changes.append(int(i))
    bounds = [0] + [c + 1 for c in changes] + [len(a)]
    periods = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e - s < fps * 4:
            continue
        frame = a[max(s, e - fps)]                   # final (fully built) state of the slide
        blank = frame.std() < 6 or frame.mean() < 25
        periods.append([s / fps, e / fps, bool(blank), frame])
    # A bullet reveal only ADDS content: every pixel that changes into the next state was
    # plain slide background before. Mark such states as builds (keep only the final one).
    for i, pr in enumerate(periods):
        nxt = periods[i + 1] if i + 1 < len(periods) else None
        build = False
        if nxt is not None and not pr[2] and not nxt[2]:
            cur, nf = pr[3], nxt[3]
            bgv = np.median(cur)
            changed = np.abs(cur - nf) > 25
            if changed.mean() > 0.002:
                was_bg = np.abs(cur[changed] - bgv) < 18
                build = bool(was_bg.mean() > 0.9)
        pr.append(build)
    periods = [[s_, e_, bl, build] for s_, e_, bl, _, build in periods]
    return {"changes": [(c + 1) / fps for c in changes], "periods": periods}


def grab(src: Path, t: float, box, width: int = 640) -> Image.Image:
    cw, ch, cx, cy = box
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(src),
                        "-frames:v", "1", "-vf", f"crop={cw}:{ch}:{cx}:{cy},scale={width}:-2:flags=lanczos",
                        "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True)
    return Image.open(io.BytesIO(r.stdout)).convert("RGB")


# --------------------------------------------------------------- primitives
def rounded(im: Image.Image, r: int) -> Image.Image:
    im = im.convert("RGBA")
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, im.width - 1, im.height - 1], r, fill=255)
    im.putalpha(m)
    return im


def shadow(canvas: Image.Image, xy, size, r: int, blur: int, alpha: int = 150, dy: int = 10):
    x, y = xy
    w, h = size
    pad = blur * 3
    s = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
    ImageDraw.Draw(s).rounded_rectangle([pad, pad, pad + w, pad + h], r, fill=alpha)
    s = s.filter(ImageFilter.GaussianBlur(blur))
    layer = Image.new("RGBA", s.size, (0, 0, 0, 0))
    layer.putalpha(s)
    canvas.alpha_composite(layer, (x - pad, y - pad + dy))


def glass(canvas: Image.Image, box, r: int, alpha: int = 215, border: bool = True):
    x0, y0, x1, y1 = box
    shadow(canvas, (x0, y0), (x1 - x0, y1 - y0), r, blur=18, alpha=120)
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle(box, r, fill=GLASS + (alpha,))
    if border:
        d.rounded_rectangle(box, r, outline=(255, 255, 255, 34), width=2)
    canvas.alpha_composite(layer)


def wrap(text: str, f: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if f.getlength(t) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def spaced(d: ImageDraw.ImageDraw, xy, text: str, f, fill, tracking: float):
    x, y = xy
    for chr_ in text:
        d.text((x, y), chr_, font=f, fill=fill)
        x += f.getlength(chr_) + tracking


def backdrop(ow: int, oh: int, alpha: int) -> Image.Image:
    """Full-frame neutral dim (graphite, slightly lighter at the top) for big cards."""
    y = np.linspace(0, 1, oh // 4, dtype=np.float32)[:, None, None]
    rgb = np.array(GLASS, np.float32) + (1 - y) * 8
    rgb = np.broadcast_to(rgb, (oh // 4, ow // 4, 3))
    a = np.full((oh // 4, ow // 4, 1), alpha, np.float32)
    im = Image.fromarray(np.concatenate([rgb, a], 2).clip(0, 255).astype(np.uint8), "RGBA")
    return im.resize((ow, oh), Image.BILINEAR)


# -------------------------------------------------------------------- cards
def bullets(d: ImageDraw.ImageDraw, x: int, y: int, items: list[str], f, s: float, max_w: int,
            fill=WHITE, marker="dot", line_h: float = 1.32) -> int:
    lh = round(f.size * line_h)
    for i, it in enumerate(items):
        if marker == "num":
            d.text((x, y), f"{i + 1}", font=f, fill=ACCENT)
            tx = x + round(f.size * 1.1)
        else:
            r = round(f.size * 0.16)
            cy = y + round(f.size * 0.62)
            d.ellipse([x, cy - r, x + 2 * r, cy + r], fill=ACCENT)
            tx = x + round(f.size * 0.9)
        for j, ln in enumerate(wrap(it, f, max_w - (tx - x))[:2]):
            d.text((tx, y), ln, font=f, fill=fill)
            y += lh
        y += round(f.size * 0.45)
    return y


def chapter_card(path: Path, ow: int, oh: int, no: int, total: int, title: str,
                 points: list[str], label: str, upnext: str) -> None:
    s = oh / 1080
    im = backdrop(ow, oh, 255)
    d = ImageDraw.Draw(im)
    x0 = round(150 * s)
    num_f, lab_f, tit_f = font(round(200 * s)), font(round(28 * s), "ExtraBold"), font(round(92 * s))
    pt_f = font(round(44 * s), "ExtraBold")
    lines = wrap(title, tit_f, ow - 2 * x0)[:2]
    block = round(200 * s) + round(60 * s) + len(lines) * round(106 * s) + round(60 * s) \
        + (round(60 * s) + len(points) * round(80 * s) if points else 0)
    top = max(round(60 * s), (oh - block) // 2)
    d.text((x0 - round(8 * s), top - round(30 * s)), f"{no:02d}", font=num_f, fill=ACCENT)
    y = top + round(205 * s)
    spaced(d, (x0, y), f"{label} {no} / {total}".upper(), lab_f, MUTED, 6 * s)
    y += round(52 * s)
    for ln in lines:
        d.text((x0, y), ln, font=tit_f, fill=WHITE)
        y += round(106 * s)
    if points:
        y += round(40 * s)
        spaced(d, (x0, y), upnext.upper(), lab_f, MUTED, 6 * s)
        y += round(56 * s)
        bullets(d, x0, y, points, pt_f, s, ow - 2 * x0, fill=(232, 232, 236))
    im.save(path)


def recap_card(path: Path, ow: int, oh: int, no: int, title: str, items: list[str], kicker: str) -> None:
    """End-of-chapter 'what to remember' card - big, readable, numbered."""
    s = oh / 1080
    im = backdrop(ow, oh, 255)
    d = ImageDraw.Draw(im)
    x0 = round(150 * s)
    kick_f, tit_f, it_f = font(round(30 * s), "ExtraBold"), font(round(64 * s)), font(round(54 * s), "ExtraBold")
    est = round(150 * s) + sum(min(2, len(wrap(it, it_f, ow - 2 * x0 - round(60 * s)))) * round(71 * s)
                              + round(24 * s) for it in items)
    y = max(round(80 * s), (oh - est - round(120 * s)) // 2)
    spaced(d, (x0, y), f"{kicker} · {no:02d}".upper(), kick_f, ACCENT, 7 * s)
    y += round(56 * s)
    d.text((x0, y), title, font=tit_f, fill=MUTED)
    y += round(120 * s)
    bullets(d, x0, y, items, it_f, s, ow - 2 * x0, fill=WHITE, marker="num")
    im.save(path)


def title_card(path: Path, ow: int, oh: int, title: str, sub: str, kicker: str) -> None:
    s = oh / 1080
    im = backdrop(ow, oh, 255)
    d = ImageDraw.Draw(im)
    x0 = round(150 * s)
    tit_f, sub_f, kick_f = font(round(112 * s)), font(round(38 * s), "ExtraBold"), font(round(30 * s), "ExtraBold")
    lines = wrap(title, tit_f, ow - 2 * x0)[:3]
    block = len(lines) * round(128 * s)
    y = (oh - block) // 2 - round(40 * s)
    spaced(d, (x0, y - round(70 * s)), kicker.upper(), kick_f, ACCENT, 7 * s)
    for ln in lines:
        d.text((x0, y), ln, font=tit_f, fill=WHITE)
        y += round(128 * s)
    d.rounded_rectangle([x0, y + round(14 * s), x0 + round(140 * s), y + round(26 * s)], round(6 * s), fill=ACCENT)
    if sub:
        d.text((x0, y + round(60 * s)), sub, font=sub_f, fill=MUTED)
    im.save(path)


def callout(path: Path, oh: int, title: str, body: str, kicker: str) -> tuple[int, int]:
    """Compact glass card with an accent bar; returns its size (placed top-right)."""
    s = oh / 1080
    tf, bf, kf = font(round(46 * s)), font(round(30 * s), "ExtraBold"), font(round(22 * s), "ExtraBold")
    pad, bar = round(30 * s), round(8 * s)
    maxw = round(640 * s)
    tl = wrap(title, tf, maxw)[:2]
    bl = wrap(body, bf, maxw)[:3] if body else []
    w = int(max([tf.getlength(x) for x in tl] + [bf.getlength(x) for x in bl] + [kf.getlength(kicker) * 1.3])) \
        + 2 * pad + bar + round(10 * s)
    h = pad * 2 + round(34 * s) + len(tl) * round(56 * s) + (round(14 * s) + len(bl) * round(40 * s) if bl else 0)
    m = round(40 * s)
    im = Image.new("RGBA", (w + 2 * m, h + 2 * m), (0, 0, 0, 0))
    glass(im, (m, m, m + w, m + h), round(22 * s), alpha=232)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([m + pad, m + pad, m + pad + bar, m + h - pad], bar // 2, fill=ACCENT)
    x = m + pad + bar + round(22 * s)
    y = m + pad - round(4 * s)
    spaced(d, (x, y), kicker.upper(), kf, ACCENT, 4 * s)
    y += round(36 * s)
    for ln in tl:
        d.text((x, y), ln, font=tf, fill=WHITE)
        y += round(56 * s)
    if bl:
        y += round(10 * s)
        for ln in bl:
            d.text((x, y), ln, font=bf, fill=MUTED)
            y += round(40 * s)
    im.save(path)
    return im.size


# ------------------------------------------------------- focus + picture-in-picture
def content_timeline(src: Path, box, step: float = 5.0, W: int = 320) -> list:
    """Content map of the slide every `step` seconds (one decode pass)."""
    cw, ch, cx, cy = box
    H = round(W * ch / cw) // 2 * 2
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf",
                        f"fps=1/{step},crop={cw}:{ch}:{cx}:{cy},scale={W}:{H}:flags=area,format=gray",
                        "-f", "rawvideo", "-"], capture_output=True, check=True)
    a = np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W)
    return [[round(i * step + step / 2, 2), content_map(Image.fromarray(f))] for i, f in enumerate(a)]


def content_map(im: Image.Image, gw: int = 64, gh: int = 40) -> dict | None:
    """Where the text/graphics are on a slide: normalized bbox + coarse occupancy grid.
    Title band (top 16 %) and footer (bottom 7 %) are ignored, as are full-width bars."""
    a = np.asarray(im.convert("L"), np.float32)
    H, W = a.shape
    m = np.abs(a - np.median(a)) > 45
    m[:int(H * 0.16)] = False
    m[int(H * 0.93):] = False
    m[m.mean(1) > 0.6] = False
    ys, xs = np.where(m)
    if len(xs) < 30:
        return None
    x0, x1 = np.percentile(xs, [0.5, 99.5]) / W
    y0, y1 = np.percentile(ys, [0.5, 99.5]) / H
    grid = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((gw, gh), Image.BOX)) > 8
    return {"bbox": [float(x0), float(y0), float(x1), float(y1)],
            "grid": ["".join("1" if v else "0" for v in row) for row in grid]}


def grid_covered(cm: dict, rx0: float, ry0: float, rx1: float, ry1: float) -> float:
    """Fraction of content cells inside a normalized rectangle."""
    g = np.array([[c == "1" for c in row] for row in cm["grid"]])
    gh, gw = g.shape
    tot = g.sum() or 1
    sub = g[int(ry0 * gh):int(np.ceil(ry1 * gh)), int(rx0 * gw):int(np.ceil(rx1 * gw))]
    return float(sub.sum()) / tot


def pip_assets(d: Path, pw: int, ph: int, r: int) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    mask, sh = d / f"pipmask_{pw}x{ph}.png", d / f"pipshadow_{pw}x{ph}.png"
    if not mask.exists():
        m = Image.new("L", (pw, ph), 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, pw - 1, ph - 1], r, fill=255)
        m.save(mask)
    pad = 48
    if not sh.exists():
        im = Image.new("RGBA", (pw + 2 * pad, ph + 2 * pad), (0, 0, 0, 0))
        shadow(im, (pad, pad), (pw, ph), r, blur=20, alpha=190, dy=12)
        ImageDraw.Draw(im).rounded_rectangle([pad - 3, pad - 3, pad + pw + 2, pad + ph + 2], r + 3,
                                             outline=(255, 255, 255, 60), width=3)
        im.save(sh)
    return {"mask": mask, "shadow": sh, "pad": pad}


def procedural_broll(path: Path, w: int, h: int, seconds: int = 180) -> Path:
    """Original fallback b-roll: pixel-art Game of Life in the house palette, re-seeded
    every 30 s so it never settles. Rendered once and cached."""
    if path.exists():
        return path
    cw, ch = w // 4, h // 4
    parts, n = [], seconds // 30
    for i in range(n):
        parts.append(f"life=s={cw}x{ch}:r=15:ratio=0.09:seed={1000 + i * 77}:mold=6:"
                     f"life_color=#FFE600:death_color=#141418:mold_color=#3A3A46,trim=duration=30[l{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[l{i}]" for i in range(n)) + \
        f"concat=n={n}:v=1:a=0,scale={w}:{h}:flags=neighbor,fps=30,format=yuv420p[v]"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-filter_complex", graph,
                    "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(path)], check=True)
    return path


# ------------------------------------------------------------------ AI notes panel
def notes_panel(path: Path, w: int, h: int, oh: int, title: str) -> int:
    """Glass panel with a header; returns the y offset where notes start."""
    s = oh / 1080
    m = round(40 * s)
    im = Image.new("RGBA", (w + 2 * m, h + 2 * m), (0, 0, 0, 0))
    glass(im, (m, m, m + w, m + h), round(24 * s), alpha=238)
    d = ImageDraw.Draw(im)
    kf = font(round(26 * s), "ExtraBold")
    x, y = m + round(36 * s), m + round(34 * s)
    d.rounded_rectangle([x, y + round(4 * s), x + round(10 * s), y + round(26 * s)], round(3 * s), fill=ACCENT)
    spaced(d, (x + round(22 * s), y), title.upper(), kf, ACCENT, 5 * s)
    im.save(path)
    return round(100 * s)


def note_item(path: Path, text: str, w: int, oh: int) -> int:
    """One note line (yellow dot + wrapped text), transparent; returns its height."""
    s = oh / 1080
    f = font(round(36 * s), "ExtraBold")
    lines = wrap(text, f, w - round(40 * s))[:3]
    lh = round(48 * s)
    h = len(lines) * lh + round(8 * s)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = round(7 * s)
    d.ellipse([0, round(18 * s) - r, 2 * r, round(18 * s) + r], fill=ACCENT)
    for i, ln in enumerate(lines):
        d.text((round(30 * s), i * lh), ln, font=f, fill=(238, 238, 242))
    im.save(path)
    return h


# --------------------------------------------------------- generic Shorts-style UI
def shorts_ui(path: Path, title: str, likes: str, comments: str, share: str, handle: str, follow: str) -> None:
    """Right-hand action column + channel/title block, generic icons (no platform logos)."""
    W, H = 1080, 1920
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    # bottom gradient for legibility
    g = np.linspace(0, 1, 520, dtype=np.float32) ** 1.6
    grad = np.zeros((520, W, 4), np.uint8)
    grad[..., 3] = (g[:, None] * 170).astype(np.uint8)
    im.alpha_composite(Image.fromarray(grad, "RGBA"), (0, H - 520))
    d = ImageDraw.Draw(im)
    cf = font(34, "ExtraBold")
    sh = (0, 0, 0, 120)

    def label(cx, y, text):
        w = cf.getlength(text)
        d.text((cx - w / 2 + 2, y + 2), text, font=cf, fill=sh)
        d.text((cx - w / 2, y), text, font=cf, fill=WHITE)

    cx, y = 990, 1180
    # heart
    r = 30
    d.ellipse([cx - 2 * r + 4, y, cx + 4, y + 2 * r], fill=WHITE)
    d.ellipse([cx - 4, y, cx + 2 * r - 4, y + 2 * r], fill=WHITE)
    d.polygon([(cx - 2 * r + 6, y + r + 10), (cx + 2 * r - 6, y + r + 10), (cx, y + 2 * r + 34)], fill=WHITE)
    label(cx, y + 104, likes)
    y += 200
    # comment bubble
    d.rounded_rectangle([cx - 46, y, cx + 46, y + 70], 22, fill=WHITE)
    d.polygon([(cx - 22, y + 64), (cx - 6, y + 64), (cx - 30, y + 92)], fill=WHITE)
    for k in (-22, 0, 22):
        d.ellipse([cx + k - 6, y + 29, cx + k + 6, y + 41], fill=(30, 30, 34))
    label(cx, y + 104, comments)
    y += 200
    # share arrow
    d.polygon([(cx + 44, y + 34), (cx + 2, y), (cx + 2, y + 18), (cx - 44, y + 18), (cx - 44, y + 50),
               (cx + 2, y + 50), (cx + 2, y + 68)], fill=WHITE)
    label(cx, y + 104, share)
    # channel + title
    x0, yb = 44, 1640
    d.ellipse([x0, yb, x0 + 72, yb + 72], fill=ACCENT)
    d.text((x0 + 15, yb + 18), "S2", font=font(32), fill=(20, 20, 24))
    hf = font(38, "ExtraBold")
    d.text((x0 + 92, yb + 14), handle, font=hf, fill=WHITE)
    bx = x0 + 92 + hf.getlength(handle) + 24
    d.rounded_rectangle([bx, yb + 8, bx + cf.getlength(follow) + 44, yb + 64], 28, fill=WHITE)
    d.text((bx + 22, yb + 15), follow, font=cf, fill=(15, 15, 18))
    tf = font(40, "ExtraBold")
    ty = yb + 100
    for ln in wrap(title, tf, 860)[:2]:
        d.text((x0 + 2, ty + 2), ln, font=tf, fill=sh)
        d.text((x0, ty), ln, font=tf, fill=WHITE)
        ty += 52
    im.save(path)
