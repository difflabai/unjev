#!/usr/bin/env python3
"""
Meetup Demo Video Renderer (v2 — Zero-Jargon 2:00 Startup Cut) for unjev.

CPU-only 1080p @ 30fps H.264 renderer using PIL + numpy + ffmpeg.
Produces individual scene segments in runs/demo_video/build/segments_v2/,
keyframe previews in runs/demo_video/build/previews_v2/, and the final video at
runs/demo_video/unjev_meetup_demo.mp4.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
DEMO_DIR = RUNS_DIR / "demo_video"
BUILD_DIR = DEMO_DIR / "build"
SEGMENTS_DIR = BUILD_DIR / "segments_v2"
PREVIEWS_DIR = BUILD_DIR / "previews_v2"
ASSETS_DIR = BUILD_DIR / "assets"
CLIPS_V2_DIR = ASSETS_DIR / "clips_v2"
CAPTURES_DIR = DEMO_DIR / "captures"
FINAL_MP4 = DEMO_DIR / "unjev_meetup_demo.mp4"

W, H = 1920, 1080
FPS = 30

# Portable font discovery (prefers Montserrat + JetBrainsMonoNerd if installed, else system fallbacks)
_FONT_SEARCH_DIRS = (
    Path.home() / ".local" / "share" / "fonts",
    Path("/usr/local/share/fonts"),
    Path("/usr/share/fonts"),
    Path("/System/Library/Fonts"),
    Path("/Library/Fonts"),
)

_FONT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "sans_black": ("Montserrat-Black.otf", "Montserrat-Bold.otf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    "sans_extrabold": ("Montserrat-ExtraBold.otf", "Montserrat-Bold.otf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    "sans_bold": ("Montserrat-Bold.otf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    "sans_semibold": ("Montserrat-SemiBold.otf", "Montserrat-Bold.otf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    "sans_medium": ("Montserrat-Medium.otf", "Montserrat-Regular.otf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"),
    "sans_regular": ("Montserrat-Regular.otf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"),
    "mono_extrabold": ("JetBrainsMonoNerdFont-ExtraBold.ttf", "JetBrainsMono-ExtraBold.ttf", "AdwaitaMono-Bold.ttf", "LiberationMono-Bold.ttf", "DejaVuSansMono-Bold.ttf"),
    "mono_bold": ("JetBrainsMonoNerdFont-Bold.ttf", "JetBrainsMono-Bold.ttf", "AdwaitaMono-Bold.ttf", "LiberationMono-Bold.ttf", "DejaVuSansMono-Bold.ttf"),
    "mono_semibold": ("JetBrainsMonoNerdFont-SemiBold.ttf", "JetBrainsMono-SemiBold.ttf", "AdwaitaMono-Bold.ttf", "LiberationMono-Bold.ttf", "DejaVuSansMono-Bold.ttf"),
    "mono_medium": ("JetBrainsMonoNerdFont-Medium.ttf", "JetBrainsMono-Medium.ttf", "AdwaitaMono-Regular.ttf", "LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"),
    "mono_regular": ("JetBrainsMonoNerdFont-Regular.ttf", "JetBrainsMono-Regular.ttf", "AdwaitaMono-Regular.ttf", "LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"),
}

_DISCOVERED_FONT_INDEX: Optional[Dict[str, Path]] = None


def _get_font_index() -> Dict[str, Path]:
    global _DISCOVERED_FONT_INDEX
    if _DISCOVERED_FONT_INDEX is None:
        idx: Dict[str, Path] = {}
        wanted = {name for names in _FONT_CANDIDATES.values() for name in names}
        for root in _FONT_SEARCH_DIRS:
            if not root.is_dir():
                continue
            for p in root.rglob("*"):
                if p.name in wanted and p.name not in idx and p.is_file():
                    idx[p.name] = p
        _DISCOVERED_FONT_INDEX = idx
    return _DISCOVERED_FONT_INDEX


def _resolve_font_path(style: str) -> Optional[Path]:
    idx = _get_font_index()
    for fname in _FONT_CANDIDATES.get(style, ()):
        if fname in idx:
            return idx[fname]
    return None


_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def get_font(style: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (style, size)
    if key not in _FONT_CACHE:
        path = _resolve_font_path(style)
        if path is not None:
            _FONT_CACHE[key] = ImageFont.truetype(str(path), size)
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


# Palette (Deep Obsidian Slate + Electric Cyan / Emerald / Violet / Amber / Rose)
BG = (7, 11, 20)
SURFACE = (14, 21, 37)
BORDER = (36, 50, 78)
BORDER_BRIGHT = (56, 76, 114)

TEXT_PRIMARY = (248, 250, 252)
TEXT_SECONDARY = (176, 190, 212)
TEXT_MUTED = (112, 128, 152)

CYAN = (56, 189, 248)
CYAN_DEEP = (14, 165, 233)
EMERALD = (52, 211, 153)
VIOLET = (167, 139, 250)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)
WHITE = (255, 255, 255)


# ---------------------------------------------------------------------------
# Easing & Math Helpers
# ---------------------------------------------------------------------------

def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_back(t: float, s: float = 1.40) -> float:
    t = clamp01(t)
    t1 = t - 1.0
    return 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2)


def sub_t(t: float, start: float, dur: float) -> float:
    if dur <= 0:
        return 1.0 if t >= start else 0.0
    return clamp01((t - start) / dur)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rgba(rgb: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(round(clamp01(float(alpha)) * 255)))


# ---------------------------------------------------------------------------
# Drawing Primitives & Cached Background
# ---------------------------------------------------------------------------

_BASE_BG_CACHE: Dict[str, Image.Image] = {}


def make_base_bg(variant: str = "default") -> Image.Image:
    if variant in _BASE_BG_CACHE:
        return _BASE_BG_CACHE[variant].copy()

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[..., 0] = BG[0]
    arr[..., 1] = BG[1]
    arr[..., 2] = BG[2]

    def add_glow(cx: float, cy: float, rx: float, ry: float, color: Tuple[int, int, int], strength: float):
        d2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        g = np.exp(-1.8 * d2) * strength
        for c in range(3):
            arr[..., c] += g * color[c]

    if variant == "hook":
        add_glow(W * 0.50, H * 0.42, 780, 440, (24, 96, 168), 0.34)
        add_glow(W * 0.22, H * 0.78, 520, 360, (76, 46, 150), 0.22)
        add_glow(W * 0.80, H * 0.24, 480, 320, (16, 125, 110), 0.18)
    elif variant == "failure":
        add_glow(W * 0.50, H * 0.14, 760, 360, (140, 32, 58), 0.22)
        add_glow(W * 0.18, H * 0.82, 520, 360, (120, 72, 22), 0.14)
    else:
        add_glow(W * 0.18, H * 0.15, 660, 400, (22, 82, 148), 0.20)
        add_glow(W * 0.84, H * 0.84, 620, 380, (56, 36, 128), 0.15)

    vx = (xx - W / 2.0) / (W * 0.62)
    vy = (yy - H / 2.0) / (H * 0.62)
    vig = np.clip(1.0 - 0.26 * (vx * vx + vy * vy), 0.66, 1.0)
    arr *= vig[..., None]

    grid_x = (np.arange(W) % 48 == 0)
    grid_y = (np.arange(H) % 48 == 0)
    mask = grid_y[:, None] & grid_x[None, :]
    arr[mask] = np.clip(arr[mask] + np.array([15, 21, 34], dtype=np.float32), 0, 255)

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    _BASE_BG_CACHE[variant] = img
    return img.copy()


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_text_centered(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, ...],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.text((cx - w / 2.0 - bbox[0], cy - h / 2.0 - bbox[1]), text, font=font, fill=fill)


def wrap_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int, max_lines: int = 3) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if text_size(draw, cand, font)[0] <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [" ".join(lines[max_lines - 1 :])]
    return lines


def draw_rounded_card(
    img: Image.Image,
    box: Tuple[float, float, float, float],
    radius: int = 18,
    fill: Tuple[int, int, int, int] = (14, 21, 37, 236),
    outline: Tuple[int, int, int, int] = (40, 56, 88, 255),
    outline_width: int = 2,
    top_accent: Optional[Tuple[int, int, int, int]] = None,
    glow: Optional[Tuple[Tuple[int, int, int], float]] = None,
) -> None:
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    if glow is not None:
        g_col, g_alpha = glow
        if g_alpha > 0.01:
            pad = 24
            g_layer = Image.new("RGBA", ((x1 - x0) + pad * 2, (y1 - y0) + pad * 2), (0, 0, 0, 0))
            gd = ImageDraw.Draw(g_layer)
            gd.rounded_rectangle(
                [pad, pad, pad + (x1 - x0), pad + (y1 - y0)],
                radius=radius + 2,
                fill=rgba(g_col, g_alpha * 0.24),
                outline=rgba(g_col, g_alpha * 0.68),
                width=3,
            )
            g_layer = g_layer.filter(ImageFilter.GaussianBlur(radius=11.0))
            img.alpha_composite(g_layer, (x0 - pad, y0 - pad))

    overlay = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle(
        [2, 2, x1 - x0 + 2, y1 - y0 + 2],
        radius=radius, fill=fill, outline=outline, width=outline_width,
    )
    od.line([(radius + 4, 4), (x1 - x0 - radius, 4)], fill=(255, 255, 255, 22), width=1)
    if top_accent is not None:
        od.rounded_rectangle([14, 2, x1 - x0 - 10, 6], radius=2, fill=top_accent)
    img.alpha_composite(overlay, (x0 - 2, y0 - 2))


def draw_pill(
    img: Image.Image,
    x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    accent: Tuple[int, int, int],
    alpha: float = 1.0,
    pad_x: int = 18,
    pad_y: int = 8,
    dot: bool = False,
    anchor: str = "lt",
    solid: bool = False,
) -> Tuple[int, int, int, int]:
    alpha = float(alpha)
    if alpha <= 0.01:
        return (int(x), int(y), int(x), int(y))
    tmp = ImageDraw.Draw(img)
    bbox = tmp.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    dot_space = 18 if dot else 0
    pw = int(math.ceil(tw + pad_x * 2 + dot_space))
    ph = int(math.ceil(th + pad_y * 2))

    if anchor == "lt":
        x0, y0 = int(round(x)), int(round(y))
    elif anchor == "rt":
        x0, y0 = int(round(x - pw)), int(round(y))
    elif anchor == "mt":
        x0, y0 = int(round(x - pw / 2)), int(round(y))
    elif anchor == "mm":
        x0, y0 = int(round(x - pw / 2)), int(round(y - ph / 2))
    else:
        x0, y0 = int(round(x)), int(round(y))

    layer = Image.new("RGBA", (pw + 4, ph + 4), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    if solid:
        bg_c = rgba(accent, 0.94 * alpha)
        bd_c = rgba(WHITE, 0.25 * alpha)
        tx_c = rgba((7, 11, 20), alpha)
    else:
        bg_c = (
            int(lerp(BG[0], accent[0], 0.18)),
            int(lerp(BG[1], accent[1], 0.18)),
            int(lerp(BG[2], accent[2], 0.18)),
            int(round(234 * alpha)),
        )
        bd_c = rgba(accent, 0.65 * alpha)
        tx_c = rgba(accent, alpha)

    ld.rounded_rectangle([2, 2, pw + 1, ph + 1], radius=ph // 2, fill=bg_c, outline=bd_c, width=2)
    tx_x = 2 + pad_x
    if dot:
        dcx = tx_x + 4
        dcy = 2 + ph // 2
        ld.ellipse([dcx - 4, dcy - 4, dcx + 4, dcy + 4], fill=rgba(accent if not solid else (7, 11, 20), alpha))
        tx_x += dot_space
    tx_y = 2 + (ph - th) / 2.0 - bbox[1]
    ld.text((tx_x - bbox[0], tx_y), text, font=font, fill=tx_c)
    img.alpha_composite(layer, (x0 - 2, y0 - 2))
    return (x0, y0, x0 + pw, y0 + ph)


def draw_glow_dot(
    img: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    color: Tuple[int, int, int],
    alpha: float = 1.0,
    halo_mult: float = 3.0,
) -> None:
    radius, cx, cy, alpha = float(radius), float(cx), float(cy), float(alpha)
    if alpha <= 0.01:
        return
    r_outer = int(math.ceil(radius * halo_mult)) + 4
    size = r_outer * 2 + 1
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    c = r_outer
    hr = radius * halo_mult * 0.65
    ld.ellipse([c - hr, c - hr, c + hr, c + hr], fill=rgba(color, alpha * 0.45))
    layer = layer.filter(ImageFilter.GaussianBlur(radius=float(max(2.0, radius * 0.85))))
    ld2 = ImageDraw.Draw(layer)
    ld2.ellipse([c - radius, c - radius, c + radius, c + radius], fill=rgba(color, alpha))
    cr = max(1.5, radius * 0.42)
    ld2.ellipse([c - cr, c - cr, c + cr, c + cr], fill=rgba(WHITE, alpha * 0.85))
    img.alpha_composite(layer, (int(round(cx - c)), int(round(cy - c))))


def paste_rounded(
    base: Image.Image,
    src: Image.Image,
    pos: Tuple[int, int],
    radius: int = 16,
    alpha: float = 1.0,
    border_color: Optional[Tuple[int, int, int]] = None,
    border_width: int = 3,
) -> None:
    if alpha <= 0.01:
        return
    w, h = src.size
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=int(round(255 * clamp01(alpha))))
    src_rgba = src.convert("RGBA")
    src_rgba.putalpha(mask)
    base.alpha_composite(src_rgba, pos)
    if border_color is not None:
        bd = Image.new("RGBA", (w + 6, h + 6), (0, 0, 0, 0))
        bdd = ImageDraw.Draw(bd)
        bdd.rounded_rectangle([3, 3, w + 2, h + 2], radius=radius, outline=rgba(border_color, alpha), width=border_width)
        base.alpha_composite(bd, (pos[0] - 3, pos[1] - 3))


def draw_polyline_aa(
    img: Image.Image,
    pts: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int],
    width: int = 4,
    alpha: float = 1.0,
    glow: bool = True,
) -> None:
    if len(pts) < 2 or alpha <= 0.01:
        return
    if glow:
        g_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(g_layer)
        gd.line(list(pts), fill=rgba(color, alpha * 0.38), width=width + 8, joint="curve")
        g_layer = g_layer.filter(ImageFilter.GaussianBlur(radius=5.0))
        img.alpha_composite(g_layer)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.line(list(pts), fill=rgba(color, alpha), width=width, joint="curve")
    img.alpha_composite(layer)


def draw_dashed_rect(
    img: Image.Image,
    box: Tuple[float, float, float, float],
    color: Tuple[int, int, int],
    alpha: float = 1.0,
    width: int = 3,
    dash: int = 10,
    gap: int = 6,
) -> None:
    if alpha <= 0.01:
        return
    x0, y0, x1, y1 = box
    edges = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for (ax, ay), (bx, by) in edges:
        L = math.hypot(bx - ax, by - ay)
        if L < 1:
            continue
        d = 0.0
        while d < L:
            d2 = min(L, d + dash)
            ld.line(
                [(lerp(ax, bx, d / L), lerp(ay, by, d / L)), (lerp(ax, bx, d2 / L), lerp(ay, by, d2 / L))],
                fill=rgba(color, alpha), width=width,
            )
            d += dash + gap
    img.alpha_composite(layer)


def draw_cursor_pointer(img: Image.Image, x: float, y: float, alpha: float = 1.0, scale: float = 1.2) -> None:
    if alpha <= 0.01:
        return
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    pts_raw = [(0, 0), (0, 26), (7, 20), (12, 30), (16, 28), (11, 18), (20, 18)]
    pts = [(x + px * scale, y + py * scale) for px, py in pts_raw]
    shadow = [(px + 2, py + 3) for px, py in pts]
    ld.polygon(shadow, fill=(0, 0, 0, int(145 * alpha)))
    ld.polygon(pts, fill=rgba(WHITE, alpha), outline=rgba((7, 11, 20), alpha))
    img.alpha_composite(layer)


# ---------------------------------------------------------------------------
# Minimal v2 Studio Chrome (Ultra-Slim Top Bar + Bold Caption + 5-Chapter Bar)
# ---------------------------------------------------------------------------

CHAPTERS = [
    (1, "HOW IT WORKS",     24.0),
    (2, "HOW IT LEARNED",   20.0),
    (3, "PLAYING LIVE",     50.0),
    (4, "WHERE IT BREAKS",  18.0),
    (5, "TAKEAWAY",          8.0),
]


def compute_timeline() -> Tuple[float, Dict[int, Tuple[float, float]]]:
    total = sum(d for _, _, d in CHAPTERS)
    spans = {}
    cur = 0.0
    for idx, _, d in CHAPTERS:
        spans[idx] = (cur, cur + d)
        cur += d
    return total, spans


def draw_chrome(
    img: Image.Image,
    ch_num: int,
    ch_label: str,
    global_t: float,
    right_badge: Optional[Tuple[str, Tuple[int, int, int]]] = None,
    caption: Optional[str] = None,
    top_alpha: float = 1.0,
) -> None:
    total_dur, spans = compute_timeline()
    draw = ImageDraw.Draw(img)

    # Ultra-slim 58px top bar (leaves maximum vertical room for HUGE gameplay!)
    if top_alpha > 0.01:
        bar = Image.new("RGBA", (W, 58), (7, 11, 20, int(185 * top_alpha)))
        bd = ImageDraw.Draw(bar)
        bd.line([(0, 57), (W, 57)], fill=(36, 50, 78, int(130 * top_alpha)), width=1)
        img.alpha_composite(bar, (0, 0))

        draw_glow_dot(img, 48, 29, radius=4.5, color=CYAN, alpha=top_alpha, halo_mult=2.4)
        draw.text((66, 17), "UNJEV", font=get_font("mono_extrabold", 20), fill=rgba(TEXT_PRIMARY, top_alpha))
        draw.line([(152, 16), (152, 42)], fill=rgba(BORDER_BRIGHT, top_alpha), width=2)
        draw.text((170, 19), f"0{ch_num} · {ch_label}", font=get_font("mono_bold", 17), fill=rgba(TEXT_SECONDARY, top_alpha))

        if right_badge is not None:
            btxt, bcol = right_badge
            draw_pill(img, W - 40, 12, btxt, get_font("mono_bold", 16), bcol, alpha=top_alpha, pad_x=15, pad_y=6, dot=True, anchor="rt")

    # Crisp high-contrast bottom caption (readable on phones with sound OFF)
    if caption:
        cap_h = 84
        cap_y = H - cap_h - 8
        cap_bg = Image.new("RGBA", (W, cap_h), (7, 11, 20, 224))
        cd = ImageDraw.Draw(cap_bg)
        cd.line([(0, 0), (W, 0)], fill=(38, 54, 84, 185), width=1)
        img.alpha_composite(cap_bg, (0, cap_y))
        draw_text_centered(draw, W / 2, cap_y + cap_h / 2, caption, get_font("sans_bold", 26), rgba(TEXT_PRIMARY, 0.98))

    # 5-Chapter progress bar (y=H-8..H)
    pb = Image.new("RGBA", (W, 8), (7, 11, 20, 245))
    pd = ImageDraw.Draw(pb)
    gap = 4
    for idx, _, _ in CHAPTERS:
        s0, s1 = spans[idx]
        x0 = int(round((s0 / total_dur) * W)) + (gap // 2 if idx > 1 else 0)
        x1 = int(round((s1 / total_dur) * W)) - (gap // 2 if idx < len(CHAPTERS) else 0)
        pd.rectangle([x0, 1, x1, 7], fill=(28, 39, 64, 225))
        c = AMBER if idx == 4 else CYAN
        if global_t >= s1:
            fx = x1
        elif global_t > s0:
            fx = int(round(lerp(x0, x1, clamp01((global_t - s0) / max(1e-6, s1 - s0)))))
        else:
            fx = x0
        if fx > x0:
            pd.rectangle([x0, 1, fx, 7], fill=rgba(c, 0.96))
    img.alpha_composite(pb, (0, H - 8))


# ---------------------------------------------------------------------------
# Data & Clip Loaders (Cached Per Worker Process)
# ---------------------------------------------------------------------------

_CONVERGENCE_CACHE: Optional[Dict] = None
_CLIP_CACHE: Dict[str, Tuple[np.memmap, Dict]] = {}
_ARENA_STEPS_CACHE: Dict[Tuple[str, str, str], List[Dict]] = {}
_CHROMIUM_EP_CACHE: Dict[str, Dict] = {}
_SCREENSPOT_CACHE: Optional[Dict] = None
_PNG_CACHE: Dict[Tuple[str, int, int], Image.Image] = {}


def load_v6_learning_curve() -> Tuple[List[int], List[float]]:
    global _CONVERGENCE_CACHE
    if _CONVERGENCE_CACHE is None:
        _CONVERGENCE_CACHE = json.loads((ASSETS_DIR / "convergence_data.json").read_text())
    d = _CONVERGENCE_CACHE["wait-v6"]
    return d["eval_steps"], d["eval_exact"]


def get_v2_clip_frame(clip_name: str, local_t: float) -> Image.Image:
    if clip_name not in _CLIP_CACHE:
        meta = json.loads((CLIPS_V2_DIR / f"{clip_name}.json").read_text())
        mm = np.memmap(
            CLIPS_V2_DIR / f"{clip_name}.rgb",
            dtype=np.uint8, mode="r",
            shape=(meta["n_frames"], meta["h"], meta["w"], 3),
        )
        _CLIP_CACHE[clip_name] = (mm, meta)
    mm, meta = _CLIP_CACHE[clip_name]
    idx = max(0, min(meta["n_frames"] - 1, int(round(local_t * meta["fps"]))))
    return Image.fromarray(np.asarray(mm[idx]), mode="RGB")


def get_arena_steps(run_suffix: str, step_tag: str, suite: str, ep_id: str) -> List[Dict]:
    key = (run_suffix, suite, ep_id)
    if key not in _ARENA_STEPS_CACHE:
        p = RUNS_DIR / f"unjev-md-9b-holo-fullres610-moonshot-{run_suffix}" / "arena" / step_tag / "arena_summary.json"
        d = json.loads(p.read_text())
        steps = []
        for ep in d["suites"][suite]["episodes"]:
            if ep["episode_id"] == ep_id:
                steps = ep["steps"]
                break
        _ARENA_STEPS_CACHE[key] = steps
    return _ARENA_STEPS_CACHE[key]


def load_chromium_ep(slot: str) -> Dict:
    if slot not in _CHROMIUM_EP_CACHE:
        _CHROMIUM_EP_CACHE[slot] = json.loads((CAPTURES_DIR / "chromium" / slot / "episode.json").read_text())
    return _CHROMIUM_EP_CACHE[slot]


def load_screenspot_samples() -> List[Dict]:
    global _SCREENSPOT_CACHE
    if _SCREENSPOT_CACHE is None:
        _SCREENSPOT_CACHE = json.loads((CAPTURES_DIR / "screenspot_k16" / "manifest.json").read_text())
    return _SCREENSPOT_CACHE["samples"]


def load_resized_png(path_str: str, w: int, h: int) -> Image.Image:
    key = (path_str, w, h)
    if key not in _PNG_CACHE:
        _PNG_CACHE[key] = Image.open(path_str).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    return _PNG_CACHE[key]


# ---------------------------------------------------------------------------
# Parallel Frame Renderer
# ---------------------------------------------------------------------------

def _render_frame_bytes(frame_fn: Callable[[int, float], Image.Image], idx: int, t: float) -> bytes:
    img = frame_fn(idx, t)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img.tobytes()


def render_scene_parallel(
    scene_name: str,
    duration: float,
    frame_fn: Callable[[int, float], Image.Image],
    preview_times: Sequence[float] = (0.5,),
    workers: int = 16,
    crf: int = 15,
) -> Path:
    SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SEGMENTS_DIR / f"{scene_name}.mp4"
    n_frames = int(round(duration * FPS))
    preview_indices = {int(round(clamp01(pt / max(duration, 1e-6)) * (n_frames - 1))): pt for pt in preview_times}

    t0 = time.time()
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    chunk = max(workers * 2, 32)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for base in range(0, n_frames, chunk):
            end = min(n_frames, base + chunk)
            futs = [ex.submit(_render_frame_bytes, frame_fn, i, i / FPS) for i in range(base, end)]
            for idx, fut in zip(range(base, end), futs):
                raw_bytes = fut.result()
                proc.stdin.write(raw_bytes)
                if idx in preview_indices:
                    pt = preview_indices[idx]
                    Image.frombytes("RGB", (W, H), raw_bytes).save(PREVIEWS_DIR / f"{scene_name}_t{pt:.1f}s.png")

    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {scene_name}")
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[render] {scene_name:22s}: {n_frames:4d}f ({duration:4.1f}s) -> {sz_mb:.2f} MB in {time.time() - t0:.1f}s", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# CH 1 — SCENE 01: HOOK (6.0s, global 0.0..6.0)
# ---------------------------------------------------------------------------

_HOOK_RNG = np.random.default_rng(7)
_HOOK_PTS = np.column_stack([
    _HOOK_RNG.uniform(80, W - 80, 44),
    _HOOK_RNG.uniform(80, H - 100, 44),
    _HOOK_RNG.uniform(-14, 14, 44),
    _HOOK_RNG.uniform(-10, 10, 44),
    _HOOK_RNG.uniform(2.4, 5.2, 44),
    _HOOK_RNG.uniform(0, 2 * math.pi, 44),
])


def frame_v2_01_hook(idx: int, t: float) -> Image.Image:
    dur = 6.0
    img = make_base_bg("hook")
    draw = ImageDraw.Draw(img)

    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.35, 0.35))
    cloud_a = ease_out_cubic(sub_t(t, 0.0, 0.8)) * fade_out

    pts = [((x0 + vx * t) % W, (y0 + vy * t) % H, float(r), float(ph)) for x0, y0, vx, vy, r, ph in _HOOK_PTS]
    ll = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(ll)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
            if d < 180:
                ld.line([(pts[i][0], pts[i][1]), (pts[j][0], pts[j][1])], fill=rgba(CYAN, (1.0 - d / 180.0) * 0.16 * cloud_a), width=1)
    img.alpha_composite(ll)
    for i, (px, py, r, ph) in enumerate(pts):
        col = CYAN if i % 3 != 0 else (EMERALD if i % 2 == 0 else VIOLET)
        draw_glow_dot(img, px, py, radius=r, color=col, alpha=0.45 * (0.55 + 0.45 * math.sin(t * 2.2 + ph)) * cloud_a, halo_mult=2.5)

    # Eyebrow pill
    a_eye = ease_out_cubic(sub_t(t, 0.10, 0.45)) * fade_out
    draw_pill(img, W / 2, lerp(225, 200, ease_out_cubic(sub_t(t, 0.10, 0.45))), "UNJEV  ·  LIVE DEMO", get_font("mono_extrabold", 20), CYAN, alpha=a_eye, pad_x=24, pad_y=10, dot=True, anchor="mt")

    # Big conversational founder-friendly title
    f_hero = get_font("sans_black", 78)
    a1 = ease_out_cubic(sub_t(t, 0.35, 0.55)) * fade_out
    draw_text_centered(draw, W / 2, lerp(340, 310, ease_out_cubic(sub_t(t, 0.35, 0.55))), "An AI that plays games", f_hero, rgba(TEXT_PRIMARY, a1))

    a2 = ease_out_cubic(sub_t(t, 0.60, 0.55)) * fade_out
    draw_text_centered(draw, W / 2, lerp(442, 410, ease_out_cubic(sub_t(t, 0.60, 0.55))), "& uses apps — trained with a GAN", f_hero, rgba(CYAN, a2))

    # 3 super-simple pills
    pills = [
        ("Sees pixels", VIOLET, 1.25),
        ("Proposes 16 actions", CYAN, 1.60),
        ("Picks the best one", EMERALD, 1.95),
    ]
    f_p = get_font("sans_extrabold", 28)
    widths = [text_size(draw, lbl, f_p)[0] + 54 for lbl, _, _ in pills]
    gap = 28
    cx_p = (W - (sum(widths) + gap * 2)) / 2.0
    for (lbl, col, st), pw in zip(pills, widths):
        pa = ease_out_cubic(sub_t(t, st, 0.35)) * fade_out
        py = lerp(592, 558, ease_out_back(sub_t(t, st, 0.45), s=1.15))
        draw_pill(img, cx_p + pw / 2.0, py, lbl, f_p, col, alpha=pa, pad_x=27, pad_y=14, anchor="mm")
        cx_p += pw + gap

    # Clean live speed callout card
    a_spd = ease_out_cubic(sub_t(t, 2.45, 0.55)) * fade_out
    if a_spd > 0.01:
        cy = lerp(702, 676, ease_out_cubic(sub_t(t, 2.45, 0.55)))
        draw_rounded_card(
            img, (440, cy, W - 440, cy + 124), radius=20,
            fill=(14, 21, 37, int(225 * a_spd)),
            outline=rgba(EMERALD, 0.55 * a_spd),
            top_accent=rgba(EMERALD, 0.90 * a_spd),
        )
        draw_text_centered(draw, W / 2, cy + 44, "~5 actions/sec live on a single GPU", get_font("sans_extrabold", 32), rgba(TEXT_PRIMARY, a_spd))
        draw_text_centered(draw, W / 2, cy + 90, "No RL rewards  ·  No supervised action loss", get_font("mono_medium", 20), rgba(TEXT_SECONDARY, a_spd * 0.92))

    draw_chrome(img, 1, "HOW IT WORKS", t, top_alpha=0.0)
    return img


# ---------------------------------------------------------------------------
# CH 1 — SCENE 02: LIVE ARGMAX D VISUAL EXPLAINER (18.0s, global 6.0..24.0)
# ---------------------------------------------------------------------------

_ARGMAX_SLOTS = [
    (0, "Desktop App",  "View world clock"),
    (1, "Online Store", "Go to OneStopMarket homepage"),
    (4, "Map App",      "Adjust map layers"),
]


def frame_v2_02_argmax_d(idx: int, t: float) -> Image.Image:
    dur = 18.0
    global_t = 6.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.30))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.35, 0.35))
    vis = fade_in * fade_out

    samples = load_screenspot_samples()
    slot_dur = 6.0
    si = min(len(_ARGMAX_SLOTS) - 1, int(t / slot_dur))
    lt = t - si * slot_dur
    sample_idx, app_kind, nice_prompt = _ARGMAX_SLOTS[si]
    sp = samples[sample_idx]
    is_rescue = bool(sp["k16d_rescued_k1"])

    svis = ease_out_cubic(sub_t(lt, 0.0, 0.25)) * (1.0 - ease_in_out_cubic(sub_t(lt, slot_dur - 0.25, 0.25))) * vis

    # Single crisp top title (no cluttered subheader)
    draw.text((64, 72), "How argmax D Picks the Right Click", font=get_font("sans_extrabold", 42), fill=rgba(TEXT_PRIMARY, vis))
    draw_pill(img, 1856, 78, "Unseen Screens:  64%  ->  71.5%  (+114 misses rescued)", get_font("mono_bold", 17), EMERALD, alpha=vis, pad_x=16, pad_y=8, anchor="rt")

    # HUGE raw screenshot viewport (1240x744 -> x=64..1304, y=144..888)
    vx0, vy0, vw, vh = 64, 144, 1240, 744
    raw_im = load_resized_png(sp["raw_png"], vw, vh)

    # 3-beat choreography inside each 6.0s example:
    # Beat 1 (0.4..2.0s): Generator proposes 16 possible clicks (on rescues, first show 1 random try miss at 0.35s)
    # Beat 2 (2.0..3.4s): Discriminator (D) scores every click ("looks human?")
    # Beat 3 (3.4..6.0s): argmax D locks onto the winner bullseye!
    beat = 1 if lt < 2.0 else (2 if lt < 3.4 else 3)
    lock_t = ease_out_back(sub_t(lt, 3.35, 0.55), s=1.30)

    bcol = EMERALD if beat == 3 else (VIOLET if beat == 2 else CYAN)
    paste_rounded(img, raw_im, (vx0, vy0), radius=18, alpha=svis, border_color=bcol, border_width=3)

    # Subtle target box outline
    gx0, gy0, gx1, gy1 = sp["gt_bbox_norm"]
    gt_rect = (vx0 + gx0 * vw, vy0 + gy0 * vh, vx0 + gx1 * vw, vy0 + gy1 * vh)
    gt_a = ease_out_cubic(sub_t(lt, 0.20, 0.35)) * svis
    if gt_a > 0.01:
        gl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(gl).rectangle(list(gt_rect), fill=rgba(EMERALD, 0.16 * gt_a))
        img.alpha_composite(gl)
        draw_dashed_rect(img, gt_rect, EMERALD, alpha=0.95 * gt_a, width=3)

    parts = sp["particles"]
    k1_idx = sp["k1_idx"]
    win_idx = sp["winner_idx"]
    d_scores = [p["d_score"] for p in parts]
    d_min, d_max = min(d_scores), max(d_scores)
    d_span = max(1e-6, d_max - d_min)

    # 16 proposed clicks
    pop_prog = sub_t(lt, 0.90, 1.05)
    for pi, p in enumerate(parts):
        px = vx0 + p["x"] * vw
        py = vy0 + p["y"] * vh
        if pi == k1_idx and is_rescue:
            k1_a = ease_out_cubic(sub_t(lt, 0.35, 0.35)) * svis
            if k1_a > 0.01:
                kl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                kd = ImageDraw.Draw(kl)
                r_m = 15
                kd.ellipse([px - r_m, py - r_m, px + r_m, py + r_m], fill=rgba(ROSE, 0.28 * k1_a), outline=rgba(ROSE, k1_a), width=3)
                kd.line([(px - 7, py - 7), (px + 7, py + 7)], fill=rgba(ROSE, k1_a), width=3)
                kd.line([(px - 7, py + 7), (px + 7, py - 7)], fill=rgba(ROSE, k1_a), width=3)
                img.alpha_composite(kl)
                lx = px + 22 if px < vx0 + vw - 250 else px - 190
                draw_pill(img, lx, py - 16, "1 random try: miss", get_font("sans_bold", 16), ROSE, alpha=k1_a, pad_x=12, pad_y=5)
            continue
        if pi == win_idx:
            continue
        pa = ease_out_cubic(clamp01((pop_prog * 16.0 - pi) / 2.0)) * svis
        if pa > 0.01:
            nd = (p["d_score"] - d_min) / d_span
            # During beat 2+, dim low-D dots and brighten high-D dots
            score_w = 0.25 + 0.75 * nd if beat >= 2 else 0.85
            rad = (4.5 + 3.0 * nd) if beat >= 2 else 5.2
            col_p = CYAN if (beat == 1 or p["in_bbox"]) else (110, 148, 200)
            draw_glow_dot(img, px, py, radius=rad, color=col_p, alpha=score_w * pa, halo_mult=2.5)

    # Winner particle + argmax D bullseye snap
    wp = parts[win_idx]
    wx, wy = vx0 + wp["x"] * vw, vy0 + wp["y"] * vh
    w_a = ease_out_cubic(sub_t(lt, 1.55, 0.35)) * svis
    if w_a > 0.01:
        draw_glow_dot(img, wx, wy, radius=8.0 if lock_t > 0.1 else 5.5, color=AMBER if lock_t > 0.1 else CYAN, alpha=w_a, halo_mult=3.0)
    if lock_t > 0.02:
        la = clamp01(lock_t) * svis
        rr = lerp(46, 20, clamp01(lock_t))
        cl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cl)
        cd.ellipse([wx - rr, wy - rr, wx + rr, wy + rr], outline=rgba(EMERALD, la), width=4)
        cd.ellipse([wx - rr - 5, wy - rr - 5, wx + rr + 5, wy + rr + 5], outline=rgba(AMBER, 0.85 * la), width=2)
        cd.line([(wx - rr - 10, wy), (wx + rr + 10, wy)], fill=rgba(EMERALD, la), width=3)
        cd.line([(wx, wy - rr - 10), (wx, wy + rr + 10)], fill=rgba(EMERALD, la), width=3)
        img.alpha_composite(cl)
        tx = wx + 32 if wx < vx0 + vw - 260 else wx - 235
        ty = wy - 18 if wy > vy0 + 60 else wy + 24
        draw_pill(img, tx, ty, "argmax D winner ✓", get_font("mono_extrabold", 16), EMERALD, alpha=la, pad_x=13, pad_y=6, solid=True)

    # Bottom-right floating result pill inside screenshot
    if lock_t > 0.35:
        st_lbl = "MISS RESCUED BY argmax D ✓" if is_rescue else f"{sp['k16_in_bbox_count']} OF 16 CLICKS ON TARGET ✓"
        draw_pill(img, vx0 + vw - 20, vy0 + vh - 64, st_lbl, get_font("mono_extrabold", 17), EMERALD, alpha=clamp01(lock_t) * svis, pad_x=18, pad_y=9, anchor="rt", solid=True)

    # --- RIGHT EXPLAINER CARD (x=1336..1856, y=144..888) ---
    rx0, ry0, rx1, ry1 = 1336, 144, 1856, 888
    draw_rounded_card(
        img, (rx0, ry0, rx1, ry1), radius=20,
        fill=(14, 21, 37, int(238 * vis)),
        outline=rgba(bcol, 0.55 * vis),
        top_accent=rgba(bcol, 0.92 * vis),
    )

    # Screen tag & Task Prompt
    draw_pill(img, rx0 + 22, ry0 + 20, f"UNSEEN {app_kind.upper()} ({si + 1}/3)", get_font("mono_bold", 15), VIOLET, alpha=svis, pad_x=13, pad_y=5, dot=True)
    py_q = ry0 + 64
    draw.rounded_rectangle([rx0 + 22, py_q, rx1 - 22, py_q + 98], radius=14, fill=(9, 14, 26, int(242 * svis)), outline=rgba(BORDER_BRIGHT, svis), width=1)
    draw.text((rx0 + 36, py_q + 10), "TASK GIVEN TO AI", font=get_font("mono_bold", 13), fill=rgba(TEXT_MUTED, svis))
    q_lines = wrap_lines(draw, f'"{nice_prompt}"', get_font("sans_extrabold", 23), (rx1 - rx0) - 72, max_lines=2)
    for li, line in enumerate(q_lines):
        draw.text((rx0 + 36, py_q + 34 + li * 29), line, font=get_font("sans_extrabold", 23), fill=rgba(TEXT_PRIMARY, svis))

    # 3-Step Plain-English Explainer Cards (highlight active beat!)
    steps_ui = [
        (1, "1. Propose 16 clicks",    "Generator draws 16 candidate spots.", CYAN),
        (2, "2. Score each with D",    'Discriminator asks: "looks human?"',  VIOLET),
        (3, "3. Pick argmax D",        "Executes the highest-scoring click!", EMERALD),
    ]
    sy = py_q + 118
    for b_num, title_s, sub_s, col_s in steps_ui:
        active = (beat == b_num)
        done = (beat > b_num)
        bg_c = (22, 34, 60, int(240 * svis)) if active else (10, 16, 28, int(195 * svis))
        bd_c = rgba(col_s, 0.92 * svis) if active else rgba(col_s if done else BORDER, 0.45 * svis)
        draw.rounded_rectangle([rx0 + 22, sy, rx1 - 22, sy + 82], radius=14, fill=bg_c, outline=bd_c, width=2 if active else 1)
        draw.text((rx0 + 38, sy + 14), title_s, font=get_font("sans_extrabold", 21), fill=rgba(col_s if (active or done) else TEXT_MUTED, svis))
        draw.text((rx0 + 38, sy + 46), sub_s, font=get_font("sans_medium", 17), fill=rgba(TEXT_PRIMARY if active else TEXT_SECONDARY, svis))
        sy += 94

    # Clean visual Discriminator score bar mini-chart (zero z00 jargon!)
    cy_b = sy + 10
    draw.text((rx0 + 24, cy_b), "DISCRIMINATOR SCORES (16 CANDIDATES)", font=get_font("mono_bold", 14), fill=rgba(TEXT_SECONDARY, svis))
    sorted_p = sorted(parts, key=lambda p: p["d_score"], reverse=True)
    bar_prog = ease_out_cubic(sub_t(lt, 2.05, 1.05))
    bx0, by0_b = rx0 + 24, cy_b + 30
    bw_max = 350
    for ri, p in enumerate(sorted_p):
        by_r = by0_b + ri * 14
        is_w = (p["idx"] == win_idx)
        is_k1 = (p["idx"] == k1_idx)
        nv = 0.14 + 0.86 * ((p["d_score"] - d_min) / d_span)
        bw = nv * bw_max * bar_prog
        bc = EMERALD if is_w else (ROSE if (is_k1 and is_rescue) else (CYAN if p["in_bbox"] else (70, 90, 124)))
        if bw > 2:
            draw.rounded_rectangle([bx0, by_r, bx0 + bw, by_r + 9], radius=4, fill=rgba(bc, (0.98 if is_w else 0.82) * svis))
        if bar_prog > 0.55:
            if is_w:
                draw.text((bx0 + bw + 10, by_r - 3), "Best pick ✓", font=get_font("mono_bold", 14), fill=rgba(EMERALD, svis))
            elif is_k1 and is_rescue:
                draw.text((bx0 + bw + 10, by_r - 3), "1-try miss", font=get_font("mono_bold", 14), fill=rgba(ROSE, svis))

    draw_chrome(
        img, 1, "HOW IT WORKS", global_t,
        right_badge=("16 CANDIDATES -> ARGMAX D", CYAN),
        caption="Instead of one blind guess, the GAN proposes 16 clicks and its Discriminator picks the bullseye.",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# CH 2 — SCENE 03: SINGLE CLEAN LEARNING CURVE (7.0s, global 24.0..31.0)
# ---------------------------------------------------------------------------

def frame_v2_03_learning_curve(idx: int, t: float) -> Image.Image:
    dur = 7.0
    global_t = 24.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.35))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.35, 0.35))
    vis = fade_in * fade_out

    steps, accs = load_v6_learning_curve()
    max_step = float(steps[-1])

    draw.text((76, 78), "From Random Clicks to Live Control", font=get_font("sans_extrabold", 46), fill=rgba(TEXT_PRIMARY, vis))

    # Giant airy single-curve chart card (x=76..1844, y=154..936)
    cx0, cy0, cx1, cy1 = 76, 154, 1844, 936
    draw_rounded_card(
        img, (cx0, cy0, cx1, cy1), radius=24,
        fill=(14, 21, 37, int(238 * vis)),
        outline=rgba(CYAN, 0.45 * vis),
        top_accent=rgba(CYAN, 0.90 * vis),
    )

    draw.text((cx0 + 38, cy0 + 26), "ACTION ACCURACY OVER TRAINING", font=get_font("mono_bold", 18), fill=rgba(CYAN, vis))
    draw.text((cx0 + 38, cy0 + 54), "One continuous pure-GAN training run — steady climb with zero RL rewards", font=get_font("sans_medium", 20), fill=rgba(TEXT_SECONDARY, vis))

    px0, py0, px1, py1 = cx0 + 115, cy0 + 124, cx1 - 120, cy1 - 104

    def map_pt(step: float, pct: float) -> Tuple[float, float]:
        x = px0 + (step / max_step) * (px1 - px0)
        y = py1 - (pct / 80.0) * (py1 - py0)
        return (x, y)

    # Clean horizontal grid
    f_tick = get_font("mono_semibold", 18)
    for yv in [0, 20, 40, 60, 75]:
        _, gy = map_pt(0, yv)
        draw.line([(px0, gy), (px1, gy)], fill=rgba(BORDER, 0.65 * vis), width=1)
        lbl = f"{yv}%"
        tw, th = text_size(draw, lbl, f_tick)
        draw.text((px0 - tw - 16, gy - th / 2 - 2), lbl, font=f_tick, fill=rgba(TEXT_MUTED, vis))

    # Plain-English X-axis labels (NO step-count jargon)
    for frac, lbl in [(0.0, "Start"), (0.5, "Mid-training"), (1.0, "Trained")]:
        gx = px0 + frac * (px1 - px0)
        draw.line([(gx, py0), (gx, py1)], fill=rgba(BORDER, 0.40 * vis), width=1)
        draw_text_centered(draw, gx, py1 + 36, lbl, get_font("sans_bold", 21), rgba(TEXT_SECONDARY, vis))

    # Smooth left-to-right curve sweep over t = 0.5..4.6s
    sweep = ease_in_out_cubic(sub_t(t, 0.45, 4.15))
    cur_max_step = sweep * max_step

    # Lightly smooth noisy 250-step eval points with a tiny 3-point moving average for clean readability (preserving exact start & end!)
    smooth_accs = []
    for i_a in range(len(accs)):
        if i_a == 0 or i_a == len(accs) - 1:
            smooth_accs.append(accs[i_a])
        else:
            smooth_accs.append((accs[i_a - 1] + 2 * accs[i_a] + accs[i_a + 1]) / 4.0)

    pts = [map_pt(0.0, 0.0)]
    for s, a in zip(steps, smooth_accs):
        if s <= cur_max_step:
            pts.append(map_pt(s, a))
        else:
            break

    # Subtle shaded area under curve
    if len(pts) >= 2:
        area_l = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ad = ImageDraw.Draw(area_l)
        poly = [(pts[0][0], py1)] + pts + [(pts[-1][0], py1)]
        ad.polygon(poly, fill=rgba(CYAN, 0.14 * vis))
        img.alpha_composite(area_l)
        draw_polyline_aa(img, pts, CYAN, width=5, alpha=vis, glow=True)
        draw_glow_dot(img, pts[-1][0], pts[-1][1], radius=7.5, color=EMERALD, alpha=vis, halo_mult=3.2)

    # 3 Plain-English Milestone Callouts popping in as the curve passes them!
    milestones = [
        (1000,  14.8, "Random clicks",                   "Clicks miss targets",            ROSE,    1.15, (30, -86)),
        (10000, 46.4, "Clicks & types accurately",       "Finds buttons & text fields",    CYAN,    2.45, (-20, -110)),
        (36000, 66.0, "Learns timing & when to stop",    "66.5% -> 69.1% with argmax D",   EMERALD, 4.10, (-340, -118)),
    ]
    for ms_step, ms_pct, m_head, m_sub, m_col, mt0, (dx, dy) in milestones:
        ma = ease_out_back(sub_t(t, mt0, 0.55), s=1.15) * fade_out
        if ma <= 0.01:
            continue
        mx, my = map_pt(ms_step, ms_pct)
        draw_glow_dot(img, mx, my, radius=7.0, color=m_col, alpha=clamp01(ma), halo_mult=2.8)
        bx, by = mx + dx, my + dy
        draw.line([(mx, my - 8), (bx + 120, by + 68)], fill=rgba(m_col, 0.70 * clamp01(ma)), width=2)
        draw_rounded_card(
            img, (bx, by, bx + 365, by + 76), radius=14,
            fill=(10, 17, 32, int(242 * clamp01(ma))),
            outline=rgba(m_col, 0.85 * clamp01(ma)),
        )
        draw.text((bx + 18, by + 12), m_head, font=get_font("sans_extrabold", 21), fill=rgba(m_col, clamp01(ma)))
        draw.text((bx + 18, by + 42), m_sub, font=get_font("sans_medium", 17), fill=rgba(TEXT_PRIMARY, clamp01(ma)))

    # Final argmax D boost star dot at end (69.1%)
    end_a = ease_out_back(sub_t(t, 4.65, 0.55), s=1.25) * fade_out
    if end_a > 0.01:
        ex, ey = map_pt(max_step, 69.14)
        ex0, ey0 = map_pt(max_step, 66.46)
        draw.line([(ex0, ey0), (ex, ey)], fill=rgba(EMERALD, clamp01(end_a)), width=3)
        draw_glow_dot(img, ex, ey, radius=9.0, color=EMERALD, alpha=clamp01(end_a), halo_mult=3.4)
        draw.text((ex + 16, ey - 16), "69.1%", font=get_font("mono_extrabold", 28), fill=rgba(EMERALD, clamp01(end_a)))

    draw_chrome(
        img, 2, "HOW IT LEARNED", global_t,
        right_badge=("PURE GAN TRAINING", CYAN),
        caption="One smooth climb from random clicks to accurate multi-step control — with argmax D pushing it to 69.1%.",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# CH 2 — SCENE 04: DINO LEARNING PROGRESSION (13.0s, global 31.0..44.0)
# ---------------------------------------------------------------------------

def frame_v2_04_dino_progression(idx: int, t: float) -> Image.Image:
    dur = 13.0
    global_t = 31.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.35))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.35, 0.35))
    vis = fade_in * fade_out

    draw.text((64, 72), "Learning Timing — Zero-Shot on Chrome Dino", font=get_font("sans_extrabold", 42), fill=rgba(TEXT_PRIMARY, vis))
    draw_pill(img, 1856, 78, "NEVER TRAINED ON DINO", get_font("mono_bold", 16), VIOLET, alpha=vis, pad_x=16, pad_y=8, dot=True, anchor="rt")

    steps_e = get_arena_steps("wait-v2", "step10000", "dino", "dino_seed1")
    steps_m1 = get_arena_steps("wait-v5", "step35000", "dino", "dino_seed1")
    steps_m0 = get_arena_steps("wait-v5", "step35000", "dino", "dino_seed0")
    steps_t = get_arena_steps("wait-v6", "step40000", "dino", "dino_seed0")

    f_early = get_v2_clip_frame("v2_evo_early", t)
    st_e = steps_e[min(len(steps_e) - 1, int(clamp01(t / 11.4) * len(steps_e)))]

    if t < 6.2:
        f_mid = get_v2_clip_frame("v2_evo_mid1", t)
        st_m = steps_m1[min(len(steps_m1) - 1, int(clamp01(t / 5.4) * len(steps_m1)))]
    else:
        lt = t - 6.2
        f_mid = get_v2_clip_frame("v2_evo_mid0", lt)
        st_m = steps_m0[min(len(steps_m0) - 1, int(clamp01(lt / 5.1) * len(steps_m0)))]

    f_tr = get_v2_clip_frame("v2_evo_tr", t)
    st_t = steps_t[min(len(steps_t) - 1, int(clamp01(t / 12.1) * len(steps_t)))]

    pw, ph = 576, 346
    card_y0, card_y1 = 148, 956

    panels = [
        (64,                "Early",        "Spams jump non-stop",     ROSE,    f_early, st_e,
         "Clicks jump every single frame — zero awareness of cacti."),
        (64 + pw + 32,      "Mid-training", "Too cautious — freezes",  AMBER,   f_mid,   st_m,
         "Learns to wait, but waits 100% of the time and crashes."),
        (64 + 2*(pw + 32),  "Trained",      "Waits... waits... JUMPS!", EMERALD, f_tr,    st_t,
         "Stays calm on clear ground, then leaps right over every cactus!"),
    ]

    for pi, (x0, stage, headline, col, fim, st_cur, desc) in enumerate(panels):
        pa = ease_out_cubic(sub_t(t, pi * 0.18, 0.40)) * fade_out
        if pa <= 0.01:
            continue
        draw_rounded_card(
            img, (x0 - 10, card_y0, x0 + pw + 10, card_y1), radius=22,
            fill=(14, 21, 37, int(238 * pa)),
            outline=rgba(col, 0.65 * pa),
            top_accent=rgba(col, 0.95 * pa),
            glow=(col, 0.35 * pa) if pi == 2 else None,
        )
        draw_pill(img, x0 + 8, card_y0 + 20, stage.upper(), get_font("mono_extrabold", 17), col, alpha=pa, pad_x=14, pad_y=6, solid=(pi == 2))
        draw.text((x0 + 8, card_y0 + 66), headline, font=get_font("sans_extrabold", 30), fill=rgba(TEXT_PRIMARY, pa))

        vy0 = card_y0 + 118
        paste_rounded(img, fim, (x0, vy0), radius=14, alpha=pa, border_color=col, border_width=3)

        # Big super-clear live action indicator below video
        hy = vy0 + ph + 24
        atype = st_cur["action"]["type"].lower()
        bdg = st_cur.get("badge", "")
        if "COLLISION" in bdg:
            act_lbl, act_col, is_sol = "CRASH!", ROSE, True
        elif atype == "wait":
            act_lbl, act_col, is_sol = "WAIT", AMBER, False
        elif "CLEARED" in bdg:
            act_lbl, act_col, is_sol = "CLEARED! ✓", EMERALD, True
        elif "JUMP" in bdg:
            act_lbl, act_col, is_sol = "JUMP!", EMERALD, True
        else:
            act_lbl, act_col, is_sol = "JUMP / IN AIR", CYAN, False

        draw_pill(img, x0 + 8, hy, act_lbl, get_font("mono_extrabold", 24), act_col, alpha=pa, pad_x=22, pad_y=10, solid=is_sol)
        hud = st_cur.get("hud_stats", {})
        draw.text((x0 + pw - 8 - text_size(draw, f"Score {hud.get('Score', 0)}", get_font("mono_bold", 22))[0], hy + 10), f"Score {hud.get('Score', 0)}", font=get_font("mono_bold", 22), fill=rgba(TEXT_SECONDARY, pa))

        # Concise 2-line plain-English takeaway
        draw.line([(x0 + 8, hy + 74), (x0 + pw - 8, hy + 74)], fill=rgba(BORDER, pa), width=1)
        f_d = get_font("sans_semibold", 21)
        lines = wrap_lines(draw, desc, f_d, pw - 20, max_lines=2)
        for li, line in enumerate(lines):
            draw.text((x0 + 8, hy + 94 + li * 30), line, font=f_d, fill=rgba(TEXT_SECONDARY, pa))

    draw_chrome(
        img, 2, "HOW IT LEARNED", global_t,
        right_badge=("REAL SIDE-BY-SIDE FOOTAGE", EMERALD),
        caption="Early on it spams jump, mid-training it freezes — fully trained, it times every leap cleanly.",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# CH 3 — SCENE 05: CHROME DINO FULL-FOCUS WIN (12.0s, global 44.0..56.0)
# ---------------------------------------------------------------------------

def frame_v2_05_dino_live(idx: int, t: float) -> Image.Image:
    dur = 12.0
    global_t = 44.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.30))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.30, 0.30))
    vis = fade_in * fade_out

    draw.text((64, 72), "Chrome Dino — Never Trained on This Game", font=get_font("sans_extrabold", 42), fill=rgba(TEXT_PRIMARY, vis))

    steps = get_arena_steps("wait-v6", "step40000", "dino", "dino_seed0")
    clip_t = min(t, 11.35)
    fim = get_v2_clip_frame("v2_dino_win", clip_t)
    sidx = min(len(steps) - 1, int(clamp01(clip_t / 11.15) * len(steps)))
    cur = steps[sidx]

    # MASSIVE 1300x780 Dino canvas (x=64..1364, y=144..924)
    vx0, vy0 = 64, 144
    paste_rounded(img, fim, (vx0, vy0), radius=20, alpha=vis, border_color=EMERALD, border_width=3)

    if sidx >= 43:
        wa = ease_out_back(sub_t(t, 10.6, 0.45), s=1.2) * fade_out
        draw_pill(img, vx0 + 650, vy0 + 412, "45/45 SURVIVED  ·  4 OBSTACLES CLEARED ✓", get_font("mono_extrabold", 22), EMERALD, alpha=clamp01(wa), pad_x=22, pad_y=11, anchor="mm", solid=True)

    # Slim, bold right card (x=1396..1856, y=144..924)
    rx0, ry0, rx1, ry1 = 1396, 144, 1856, 924
    draw_rounded_card(
        img, (rx0, ry0, rx1, ry1), radius=22,
        fill=(14, 21, 37, int(238 * vis)),
        outline=rgba(EMERALD, 0.55 * vis),
        top_accent=rgba(EMERALD, 0.95 * vis),
    )

    draw.text((rx0 + 26, ry0 + 26), "LIVE DECISION", font=get_font("mono_bold", 16), fill=rgba(TEXT_MUTED, vis))
    atype = cur["action"]["type"].lower()
    bdg = cur.get("badge", "")
    if atype == "wait":
        big_act, big_col, sol = "WAIT", AMBER, True
    elif "CLEARED" in bdg:
        big_act, big_col, sol = "CLEARED! ✓", EMERALD, True
    elif "JUMP" in bdg:
        big_act, big_col, sol = "JUMP!", EMERALD, True
    else:
        big_act, big_col, sol = "AIRBORNE", CYAN, False

    draw_pill(img, (rx0 + rx1) / 2, ry0 + 96, big_act, get_font("mono_extrabold", 38), big_col, alpha=vis, pad_x=38, pad_y=16, anchor="mm", solid=sol)

    # Big clean stats
    hud = cur.get("hud_stats", {})
    stats = [
        ("SCORE", f"{hud.get('Score', 0)}", EMERALD),
        ("OBSTACLES CLEARED", f"{hud.get('Cleared', 0)} of 4", CYAN),
        ("LIVE SPEED", "~5 / sec", VIOLET),
    ]
    sy = ry0 + 168
    for lbl, val, col in stats:
        draw.rounded_rectangle([rx0 + 24, sy, rx1 - 24, sy + 96], radius=16, fill=(9, 14, 26, int(235 * vis)), outline=rgba(BORDER, vis), width=1)
        draw.text((rx0 + 42, sy + 12), lbl, font=get_font("mono_bold", 14), fill=rgba(TEXT_MUTED, vis))
        draw.text((rx0 + 42, sy + 36), val, font=get_font("mono_extrabold", 38), fill=rgba(col, vis))
        sy += 112

    # Live timing rhythm strip
    ty = sy + 12
    draw.text((rx0 + 26, ty), "LIVE TIMING RHYTHM", font=get_font("mono_bold", 15), fill=rgba(TEXT_SECONDARY, vis))
    draw.text((rx0 + 26, ty + 24), "Amber = WAIT   ·   Blue/Green = JUMP", font=get_font("sans_medium", 16), fill=rgba(TEXT_MUTED, vis))
    bar_w = (rx1 - rx0 - 52) / 45.0
    for k_i in range(45):
        bx = rx0 + 26 + k_i * bar_w
        if k_i <= sidx:
            sk = steps[k_i]
            ak = sk["action"]["type"].lower()
            bk = sk.get("badge", "")
            ck = AMBER if ak == "wait" else (EMERALD if "CLEARED" in bk else CYAN)
            bh = 52 if "CLEARED" in bk else (38 if ak == "click" else 24)
            draw.rounded_rectangle([bx, ty + 114 - bh, bx + bar_w - 2, ty + 114], radius=2, fill=rgba(ck, vis))
        else:
            draw.rounded_rectangle([bx, ty + 104, bx + bar_w - 2, ty + 114], radius=2, fill=rgba(BORDER, 0.50 * vis))

    # Win rate callout
    draw.line([(rx0 + 24, ry1 - 102), (rx1 - 24, ry1 - 102)], fill=rgba(BORDER, vis), width=1)
    draw.text((rx0 + 26, ry1 - 84), "Zero-shot result:", font=get_font("sans_semibold", 19), fill=rgba(TEXT_SECONDARY, vis))
    draw.text((rx0 + 26, ry1 - 54), "Won 2 of 3 games (score 850)", font=get_font("sans_extrabold", 23), fill=rgba(EMERALD, vis))

    draw_chrome(
        img, 3, "PLAYING LIVE", global_t,
        right_badge=("ZERO-SHOT · NEVER SEEN BEFORE", EMERALD),
        caption="Zero-shot Chrome Dino: waits calmly on open track, jumps on cue — 4 obstacles cleared, score 850 (2/3 wins).",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# CH 3 — SCENE 06: LIVE MULTI-STEP WEB APPS (22.0s, global 56.0..78.0)
# ---------------------------------------------------------------------------

_WEB_SLOTS = [
    ("win_settings_multi",        0.0,  5.0, "1/4 · Settings",     "Toggle two settings & stop",       "Unseen retro app",     False),
    ("win_search_enter_ood_both", 5.0,  5.5, "2/4 · Search",       "Search 'copper key' & press Enter", "Unseen dark-mode app", False),
    ("win_scroll_click",         10.5,  5.5, "3/4 · Scroll",       "Scroll down & install 'Delta Queue'", "Live web app",       False),
    ("win_form_submit_ood",      16.0,  6.0, "4/4 · Self-Correct", "Catches its own typo & fixes it!", "Unseen dark-mode app", True),
]


def _plain_step_label(slot: str, step_idx: int, st: Dict) -> Tuple[str, Tuple[int, int, int]]:
    ac = st["action"]
    at = ac["type"].lower()
    ev = st.get("info_event", "")
    if slot == "win_settings_multi":
        if step_idx == 0:
            return ("Click  Beta Features", CYAN)
        if step_idx == 1:
            return ("Click  Auto-Sync", CYAN)
    elif slot == "win_form_submit_ood":
        if step_idx == 0:
            return ("Click  Access Code (wrong box)", AMBER)
        if step_idx == 1:
            return ('Type  "vermillion\' in..." (typo)', AMBER)
        if step_idx == 2:
            return ("Fixes it -> clicks Tag box!", VIOLET)
        if step_idx == 3:
            return ('Type  "vermillion"', CYAN)
        if step_idx == 4:
            return ("Adjusts aim near Save", AMBER)
        if step_idx == 5:
            return ("Click  Save (success!)", EMERALD)
    if at == "click":
        if "search" in ev:
            return ("Click  Search bar", CYAN)
        if "btn_item" in ev:
            return ("Click  Install (Delta Queue)", EMERALD)
        return ("Click  target button", CYAN)
    if at == "type":
        txt = ac.get("text", "")
        if len(txt) > 16:
            txt = txt[:15] + "…"
        return (f'Type  "{txt}"', VIOLET)
    if at == "key":
        return (f"Press  {ac.get('key', 'Enter').upper()}", AMBER)
    if at == "scroll":
        return ("Scroll down", CYAN_DEEP)
    return ("Done — stops cleanly!", EMERALD)


def frame_v2_06_web_apps(idx: int, t: float) -> Image.Image:
    dur = 22.0
    global_t = 56.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.30))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.30, 0.30))
    vis = fade_in * fade_out

    active_i = 0
    for i_s, (_, s0, _, _, _, _, _) in enumerate(_WEB_SLOTS):
        if t >= s0:
            active_i = i_s
    slot, s0, sdur, tab_lbl, task_title, app_badge, is_self_corr = _WEB_SLOTS[active_i]
    lt = clamp01((t - s0) / sdur) * sdur
    ep_vis = ease_out_cubic(sub_t(lt, 0.0, 0.22)) * (1.0 - ease_in_out_cubic(sub_t(lt, sdur - 0.22, 0.22))) * vis

    ep = load_chromium_ep(slot)
    steps = ep["steps"]
    n_steps = len(steps)

    # Single crisp top header + big plain-English benchmark callout
    draw.text((64, 72), task_title, font=get_font("sans_extrabold", 40), fill=rgba(TEXT_PRIMARY, ep_vis))
    draw_pill(
        img, 1856, 78,
        "56.5% live completion  ·  41.5% clean stops (vs 0% supervised)",
        get_font("mono_bold", 16), EMERALD, alpha=vis, pad_x=16, pad_y=8, anchor="rt",
    )

    hold_dur = 1.05
    act_total = max(0.5, sdur - hold_dur)
    step_dur = act_total / n_steps
    vx0, vy0, vw, vh = 64, 144, 1260, 756

    is_final_hold = lt >= act_total
    if is_final_hold:
        cur_step_idx = n_steps - 1
        u = 1.0
        browser_im = load_resized_png(ep["raw_final_png"], vw, vh)
    else:
        cur_step_idx = min(n_steps - 1, int(lt / step_dur))
        u = (lt - cur_step_idx * step_dur) / step_dur
        st = steps[cur_step_idx]
        before_im = load_resized_png(st["before_raw_png"], vw, vh)
        after_im = load_resized_png(st["after_raw_png"], vw, vh)
        browser_im = before_im if u < 0.56 else after_im

    bcol = EMERALD if is_final_hold else (VIOLET if is_self_corr else CYAN)
    paste_rounded(img, browser_im, (vx0, vy0), radius=18, alpha=ep_vis, border_color=bcol, border_width=3)

    # Interactive cursor, particles & action pill on browser canvas
    if not is_final_hold:
        st = steps[cur_step_idx]
        ac = st["action"]
        at = ac["type"].lower()
        if at == "click":
            pa = ease_out_cubic(sub_t(u, 0.04, 0.22)) * (1.0 - sub_t(u, 0.62, 0.18)) * ep_vis
            if pa > 0.01:
                for p in st.get("k16_particles", []):
                    if p["type"].lower() == "click":
                        draw_glow_dot(img, vx0 + p["x"] * vw, vy0 + p["y"] * vh, radius=4.0, color=CYAN, alpha=0.72 * pa, halo_mult=2.2)

            prev_x, prev_y = vx0 + vw * 0.52, vy0 + vh * 0.58
            for pi in range(cur_step_idx - 1, -1, -1):
                if steps[pi]["action"]["type"].lower() == "click":
                    prev_x = vx0 + steps[pi]["action"]["x"] * vw
                    prev_y = vy0 + steps[pi]["action"]["y"] * vh
                    break
            tx, ty = vx0 + ac["x"] * vw, vy0 + ac["y"] * vh
            gl = ease_out_cubic(sub_t(u, 0.02, 0.36))
            cx, cy = lerp(prev_x, tx, gl), lerp(prev_y, ty, gl)

            rip = sub_t(u, 0.36, 0.36)
            if 0.01 < rip < 0.99:
                rr = lerp(12, 48, ease_out_cubic(rip))
                ra = (1.0 - rip) * ep_vis
                rl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                rd = ImageDraw.Draw(rl)
                rc = AMBER if st.get("info_event") == "missed_bbox" else EMERALD
                rd.ellipse([tx - rr, ty - rr, tx + rr, ty + rr], outline=rgba(rc, ra), width=4)
                img.alpha_composite(rl)
            draw_cursor_pointer(img, cx, cy, alpha=ep_vis * (1.0 - sub_t(u, 0.85, 0.15)), scale=1.25)

        elif at == "type":
            txt = ac.get("text", "")
            shown = txt[: max(1, int(round(clamp01(u / 0.55) * len(txt))))]
            pa = ease_out_cubic(sub_t(u, 0.02, 0.18)) * (1.0 - sub_t(u, 0.84, 0.16)) * ep_vis
            draw_pill(img, vx0 + vw / 2, vy0 + vh - 60, f'TYPING:  "{shown}"', get_font("mono_extrabold", 26), VIOLET, alpha=pa, pad_x=26, pad_y=12, anchor="mm")

        elif at == "key":
            pa = ease_out_cubic(sub_t(u, 0.04, 0.18)) * (1.0 - sub_t(u, 0.84, 0.16)) * ep_vis
            draw_pill(img, vx0 + vw / 2, vy0 + vh - 60, f"PRESSES  [ {ac.get('key', 'ENTER').upper()} ]", get_font("mono_extrabold", 26), AMBER, alpha=pa, pad_x=26, pad_y=12, anchor="mm", solid=True)

        elif at == "scroll":
            pa = ease_out_cubic(sub_t(u, 0.04, 0.18)) * (1.0 - sub_t(u, 0.84, 0.16)) * ep_vis
            draw_pill(img, vx0 + vw / 2, vy0 + vh - 60 + math.sin(u * math.pi * 2) * 8, "SCROLLING DOWN ↓", get_font("mono_extrabold", 24), CYAN, alpha=pa, pad_x=24, pad_y=11, anchor="mm", solid=True)

        elif at == "done":
            pa = ease_out_back(sub_t(u, 0.06, 0.32), s=1.2) * ep_vis
            draw_pill(img, vx0 + vw / 2, vy0 + vh - 60, "STOPS CLEANLY:  DONE ✓", get_font("mono_extrabold", 26), EMERALD, alpha=clamp01(pa), pad_x=26, pad_y=12, anchor="mm", solid=True)

    if is_final_hold:
        sa = ease_out_back(sub_t(lt - act_total, 0.0, 0.32), s=1.2) * ep_vis
        draw_pill(img, vx0 + vw - 22, vy0 + vh - 68, "FINISHED & STOPPED CLEANLY ✓", get_font("mono_extrabold", 22), EMERALD, alpha=clamp01(sa), pad_x=22, pad_y=11, anchor="rt", solid=True)

    # Show self-correction banner cleanly during recovery steps (steps 2..5), clearing before DONE pill!
    if is_self_corr and (2 <= cur_step_idx <= 5) and not is_final_hold:
        sc_a = ease_out_cubic(sub_t(lt, 1.4, 0.35)) * ep_vis
        draw_pill(img, vx0 + 22, vy0 + vh - 66, "SELF-CORRECTION: notices mistake -> switches to Tag -> saves!", get_font("sans_extrabold", 19), VIOLET, alpha=sc_a, pad_x=16, pad_y=9, anchor="lt")

    # --- RIGHT CLEAN STEP CHECKLIST (x=1356..1856, y=144..900) ---
    rx0, ry0, rx1, ry1 = 1356, 144, 1856, 900
    draw_rounded_card(
        img, (rx0, ry0, rx1, ry1), radius=20,
        fill=(14, 21, 37, int(238 * vis)),
        outline=rgba(bcol, 0.55 * vis),
        top_accent=rgba(bcol, 0.92 * vis),
    )

    # 2x2 clean reel selector pills
    for i_t, (_, _, _, tlbl, _, _, _) in enumerate(_WEB_SLOTS):
        ci, ri = i_t % 2, i_t // 2
        is_a = (i_t == active_i)
        draw_pill(img, rx0 + 20 + ci * 234, ry0 + 20 + ri * 40, tlbl, get_font("mono_bold", 15), EMERALD if is_a else TEXT_MUTED, alpha=vis if is_a else 0.55 * vis, pad_x=12, pad_y=6, solid=is_a)

    # App context pill
    draw_pill(img, rx0 + 20, ry0 + 114, app_badge.upper(), get_font("mono_bold", 15), VIOLET if "Unseen" in app_badge else CYAN, alpha=ep_vis, pad_x=14, pad_y=6, dot=True)

    # Clean plain-English prompt box
    iy0 = ry0 + 158
    draw.rounded_rectangle([rx0 + 20, iy0, rx1 - 20, iy0 + 114], radius=14, fill=(9, 14, 26, int(240 * ep_vis)), outline=rgba(BORDER_BRIGHT, ep_vis), width=1)
    draw.text((rx0 + 34, iy0 + 10), "USER INSTRUCTION", font=get_font("mono_bold", 13), fill=rgba(TEXT_MUTED, ep_vis))
    f_ins = get_font("sans_bold", 20)
    for li, line in enumerate(wrap_lines(draw, f'"{ep["instruction"]}"', f_ins, (rx1 - rx0) - 68, max_lines=3)):
        draw.text((rx0 + 34, iy0 + 34 + li * 25), line, font=f_ins, fill=rgba(TEXT_PRIMARY, ep_vis))

    # Plain-English Live Actions
    ly0 = iy0 + 132
    draw.text((rx0 + 22, ly0), "LIVE ACTIONS", font=get_font("mono_bold", 15), fill=rgba(TEXT_MUTED, ep_vis))
    row_y = ly0 + 32
    row_h = 54 if n_steps <= 5 else 46
    f_st = get_font("sans_bold", 19 if n_steps <= 5 else 17)
    for si_s in range(n_steps):
        if si_s > cur_step_idx and not is_final_hold:
            break
        lbl_s, c_s = _plain_step_label(slot, si_s, steps[si_s])
        is_now = (si_s == cur_step_idx and not is_final_hold)
        draw.rounded_rectangle(
            [rx0 + 20, row_y, rx1 - 20, row_y + row_h - 8], radius=12,
            fill=(24, 38, 66, int(235 * ep_vis)) if is_now else (10, 16, 30, int(195 * ep_vis)),
            outline=rgba(c_s, 0.90 * ep_vis) if is_now else rgba(BORDER, 0.75 * ep_vis),
            width=2 if is_now else 1,
        )
        draw.text((rx0 + 34, row_y + (row_h - 30) // 2), f"{si_s + 1}.  {lbl_s}", font=f_st, fill=rgba(c_s, ep_vis))
        row_y += row_h

    draw_chrome(
        img, 3, "PLAYING LIVE", global_t,
        right_badge=("LIVE CHROMIUM BROWSER · PIXELS ONLY", CYAN),
        caption="Real multi-step browser tasks: clicks, types, presses Enter, scrolls, fixes its own typo, and knows when to stop.",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# CH 3 — SCENE 07: MINESWEEPER FULL-FOCUS (9.0s, global 78.0..87.0)
# ---------------------------------------------------------------------------

def frame_v2_07_minesweeper(idx: int, t: float) -> Image.Image:
    dur = 9.0
    global_t = 78.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.30))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.30, 0.30))
    vis = fade_in * fade_out

    draw.text((64, 72), "Minesweeper — Never Seen Before", font=get_font("sans_extrabold", 42), fill=rgba(TEXT_PRIMARY, vis))

    # HUGE cleanly cropped Minesweeper board (1320x716, NO blue Arena header bar!)
    vx0, vy0 = 64, 152
    fim = get_v2_clip_frame("v2_mine_live", min(t, 8.55))
    paste_rounded(img, fim, (vx0, vy0), radius=20, alpha=vis, border_color=CYAN, border_width=3)

    # Clean floating live badge when safe squares open!
    if 1.8 < t < 4.4:
        draw_pill(img, vx0 + 1320 - 24, vy0 + 24, "OPENS SAFE TILE ✓", get_font("mono_extrabold", 20), EMERALD, alpha=vis, pad_x=18, pad_y=9, anchor="rt", solid=True)
    elif 5.1 < t < 7.8:
        draw_pill(img, vx0 + 1320 - 24, vy0 + 24, "OPENS 2ND SAFE TILE ✓", get_font("mono_extrabold", 20), EMERALD, alpha=vis, pad_x=18, pad_y=9, anchor="rt", solid=True)

    # Slim bold right card (x=1416..1856, y=152..868)
    rx0, ry0, rx1, ry1 = 1416, 152, 1856, 868
    draw_rounded_card(
        img, (rx0, ry0, rx1, ry1), radius=22,
        fill=(14, 21, 37, int(238 * vis)),
        outline=rgba(CYAN, 0.55 * vis),
        top_accent=rgba(CYAN, 0.92 * vis),
    )

    draw_pill(img, rx0 + 24, ry0 + 24, "ZERO-SHOT PLAY", get_font("mono_bold", 16), VIOLET, alpha=vis, pad_x=14, pad_y=6, dot=True)

    cards = [
        ("0 mines hit",       "Across all 10 games played",        EMERALD),
        ("Opens safe tiles",  "Explores dark tiles carefully",     CYAN),
        ("Honest limit",      "Doesn't know number logic yet",     AMBER),
    ]
    cy = ry0 + 86
    for big, sub, col in cards:
        draw.rounded_rectangle([rx0 + 24, cy, rx1 - 24, cy + 160], radius=16, fill=(9, 14, 26, int(235 * vis)), outline=rgba(col, 0.45 * vis), width=2)
        draw.text((rx0 + 44, cy + 28), big, font=get_font("sans_extrabold", 34), fill=rgba(col, vis))
        f_s = get_font("sans_semibold", 20)
        for li, line in enumerate(wrap_lines(draw, sub, f_s, (rx1 - rx0) - 88, max_lines=2)):
            draw.text((rx0 + 44, cy + 84 + li * 28), line, font=f_s, fill=rgba(TEXT_SECONDARY, vis))
        cy += 182

    draw_chrome(
        img, 3, "PLAYING LIVE", global_t,
        right_badge=("ZERO-SHOT · NEVER SEEN BEFORE", CYAN),
        caption="Never trained on Minesweeper — explores carefully, 0 mines hit across 10 games (doesn't know the number rules yet).",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# CH 3 — SCENE 08: SOLITAIRE FULL-FOCUS (7.0s, global 87.0..94.0)
# ---------------------------------------------------------------------------

def frame_v2_08_solitaire(idx: int, t: float) -> Image.Image:
    dur = 7.0
    global_t = 87.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.30))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.30, 0.30))
    vis = fade_in * fade_out

    draw.text((64, 72), "Klondike Solitaire — Never Seen Before", font=get_font("sans_extrabold", 42), fill=rgba(TEXT_PRIMARY, vis))

    # HUGE cleanly cropped green felt Solitaire board (1320x728, NO Seed #2 top bar!)
    vx0, vy0 = 64, 148
    fim = get_v2_clip_frame("v2_sol_live", t)
    paste_rounded(img, fim, (vx0, vy0), radius=20, alpha=vis, border_color=EMERALD, border_width=3)

    # Slim bold right card (x=1416..1856, y=148..876)
    rx0, ry0, rx1, ry1 = 1416, 148, 1856, 876
    draw_rounded_card(
        img, (rx0, ry0, rx1, ry1), radius=22,
        fill=(14, 21, 37, int(238 * vis)),
        outline=rgba(EMERALD, 0.55 * vis),
        top_accent=rgba(EMERALD, 0.92 * vis),
    )

    draw_pill(img, rx0 + 24, ry0 + 24, "ZERO-SHOT PLAY", get_font("mono_bold", 16), VIOLET, alpha=vis, pad_x=14, pad_y=6, dot=True)

    cards = [
        ("62.5%",           "Legal card clicks on unseen board",   EMERALD),
        ("Live targeting",  "16 candidates cluster right on cards", CYAN),
        ("Honest limit",    "Doesn't know suit-stacking rules yet", AMBER),
    ]
    cy = ry0 + 88
    for big, sub, col in cards:
        draw.rounded_rectangle([rx0 + 24, cy, rx1 - 24, cy + 164], radius=16, fill=(9, 14, 26, int(235 * vis)), outline=rgba(col, 0.45 * vis), width=2)
        draw.text((rx0 + 44, cy + 26), big, font=get_font("sans_extrabold", 36), fill=rgba(col, vis))
        f_s = get_font("sans_semibold", 20)
        for li, line in enumerate(wrap_lines(draw, sub, f_s, (rx1 - rx0) - 88, max_lines=2)):
            draw.text((rx0 + 44, cy + 84 + li * 28), line, font=f_s, fill=rgba(TEXT_SECONDARY, vis))
        cy += 186

    draw_chrome(
        img, 3, "PLAYING LIVE", global_t,
        right_badge=("ZERO-SHOT · NEVER SEEN BEFORE", EMERALD),
        caption="Spots real cards & stacks on an unseen Klondike board (62.5% legal card clicks).",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# CH 4 — SCENE 09: HONEST FAILURES (18.0s, global 94.0..112.0 — 3x 6.0s!)
# ---------------------------------------------------------------------------

def frame_v2_09_failures(idx: int, t: float) -> Image.Image:
    dur = 18.0
    global_t = 94.0 + t
    img = make_base_bg("failure")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.30))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.30, 0.30))
    vis = fade_in * fade_out

    seg_i = min(2, int(t / 6.0))
    lt = t - seg_i * 6.0
    svis = ease_out_cubic(sub_t(lt, 0.0, 0.22)) * (1.0 - ease_in_out_cubic(sub_t(lt, 5.78, 0.22))) * vis

    specs = [
        (
            "Where It Breaks (1/3): Dino Timing Miss",
            "v2_fail_dino", 5.65, ROSE,
            "TIMING LIMIT",
            "Caught by tight cacti",
            "Won 2 of 3 games. At ~5 actions/sec, a slightly early jump lands right onto the second cactus.",
            "Won 2 of 3 — at 5 actions/sec, tight cactus spacing still catches it.",
        ),
        (
            "Where It Breaks (2/3): Stuck Clicking Search",
            "v2_fail_web", 5.75, AMBER,
            "CLICK LOOP",
            "100% hit, 0% typing",
            "Hits the search bar on this unseen online store every single time — but never switches to typing.",
            "Hits the search bar every single time, but forgets to switch from clicking to typing.",
        ),
        (
            "Where It Breaks (3/3): Chess (No Planning Yet)",
            "v2_fail_chs", 5.55, VIOLET,
            "NO GAME RULES",
            "Picks pieces, no strategy",
            "Selects its own White pawns cleanly, but single-step vision can't plan multi-move chess rules yet.",
            "Picks up its own pieces, but visual intuition alone doesn't teach chess rules or strategy.",
        ),
    ]

    title, clip_nm, max_ct, col, tag, big_head, body, caption = specs[seg_i]

    draw.text((64, 72), title, font=get_font("sans_extrabold", 42), fill=rgba(TEXT_PRIMARY, svis))

    # HUGE 1280x768 real footage on left (x=64..1344, y=144..912)
    vx0, vy0 = 64, 144
    fim = get_v2_clip_frame(clip_nm, min(lt, max_ct))
    paste_rounded(img, fim, (vx0, vy0), radius=20, alpha=svis, border_color=col, border_width=3)

    # Clean, airy right diagnosis card (x=1376..1856, y=144..912)
    rx0, ry0, rx1, ry1 = 1376, 144, 1856, 912
    draw_rounded_card(
        img, (rx0, ry0, rx1, ry1), radius=22,
        fill=(18, 18, 34, int(238 * svis)),
        outline=rgba(col, 0.65 * svis),
        top_accent=rgba(col, 0.95 * svis),
    )

    draw_pill(img, rx0 + 28, ry0 + 30, f"FAILURE {seg_i + 1} OF 3  ·  {tag}", get_font("mono_extrabold", 16), col, alpha=svis, pad_x=15, pad_y=7, dot=True)
    draw.text((rx0 + 28, ry0 + 96), big_head, font=get_font("sans_extrabold", 30), fill=rgba(TEXT_PRIMARY, svis))

    draw.line([(rx0 + 28, ry0 + 158), (rx1 - 28, ry0 + 158)], fill=rgba(col, 0.45 * svis), width=2)

    f_b = get_font("sans_semibold", 24)
    lines = wrap_lines(draw, body, f_b, (rx1 - rx0) - 56, max_lines=5)
    for li, line in enumerate(lines):
        draw.text((rx0 + 28, ry0 + 190 + li * 36), line, font=f_b, fill=rgba(TEXT_SECONDARY, svis))

    # Bottom honest takeaway pill inside card
    box_y = ry1 - 148
    draw.rounded_rectangle([rx0 + 28, box_y, rx1 - 28, ry1 - 28], radius=16, fill=(10, 14, 26, int(235 * svis)), outline=rgba(BORDER_BRIGHT, svis), width=1)
    draw.text((rx0 + 44, box_y + 18), "WHY WE SHOW THIS", font=get_font("mono_bold", 14), fill=rgba(AMBER, svis))
    draw.text((rx0 + 44, box_y + 46), "Unedited real runs — zero cherry-picking.", font=get_font("sans_semibold", 18), fill=rgba(TEXT_PRIMARY, svis))
    draw.text((rx0 + 44, box_y + 76), "Next step: memory & multi-step planning.", font=get_font("sans_medium", 17), fill=rgba(TEXT_SECONDARY, svis))

    draw_chrome(
        img, 4, "WHERE IT BREAKS", global_t,
        right_badge=("HONEST REAL FAILURES", ROSE),
        caption=caption,
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# CH 5 — SCENE 10: SIMPLE CLOSING TAKEAWAY (8.0s, global 112.0..120.0)
# ---------------------------------------------------------------------------

def frame_v2_10_takeaway(idx: int, t: float) -> Image.Image:
    dur = 8.0
    global_t = 112.0 + t
    img = make_base_bg("hook")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.40))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.50, 0.50))
    vis = fade_in * fade_out

    draw_pill(img, W / 2, 92, "UNJEV  ·  TAKEAWAY", get_font("mono_extrabold", 18), CYAN, alpha=vis, pad_x=22, pad_y=8, dot=True, anchor="mt")
    draw_text_centered(draw, W / 2, 180, "A Pure GAN Controlling Real Computers", get_font("sans_black", 58), rgba(TEXT_PRIMARY, vis))

    # Clean, bold 2x2 takeaway grid (NO dense table!)
    points = [
        ("01", "Pure GAN Policy",           "Generator proposes 16 moves — Discriminator (argmax D) picks the winner.",               CYAN,    0.35),
        ("02", "~5 Actions/Sec Live",       "Controls real browsers & games from raw pixels on a single GPU.",                        VIOLET,  0.65),
        ("03", "56.5% Live Web Completion", "41.5% knowing when to stop cleanly (vs 0% for the supervised baseline).",                EMERALD, 0.95),
        ("04", "Zero-Shot Generalization",  "2/3 Dino wins  ·  0 mines hit  ·  71.5% unseen UI clicks.",                              AMBER,   1.25),
    ]
    cw, ch = 856, 260
    gx, gy = 36, 32
    base_x = (W - (cw * 2 + gx)) / 2
    base_y = 258

    for pi, (num, title_p, body_p, col, st) in enumerate(points):
        pa = ease_out_cubic(sub_t(t, st, 0.50)) * fade_out
        if pa <= 0.01:
            continue
        ci, ri = pi % 2, pi // 2
        x0 = base_x + ci * (cw + gx)
        y0 = base_y + ri * (ch + gy) + lerp(24, 0, ease_out_cubic(sub_t(t, st, 0.50)))
        draw_rounded_card(
            img, (x0, y0, x0 + cw, y0 + ch), radius=22,
            fill=(14, 21, 37, int(238 * pa)),
            outline=rgba(col, 0.62 * pa),
            top_accent=rgba(col, 0.95 * pa),
            glow=(col, 0.30 * pa),
        )
        draw_pill(img, x0 + 30, y0 + 28, num, get_font("mono_extrabold", 20), col, alpha=pa, pad_x=16, pad_y=7)
        draw.text((x0 + 30, y0 + 84), title_p, font=get_font("sans_black", 36), fill=rgba(TEXT_PRIMARY, pa))
        f_b = get_font("sans_semibold", 24)
        for li, line in enumerate(wrap_lines(draw, body_p, f_b, cw - 60, max_lines=2)):
            draw.text((x0 + 30, y0 + 148 + li * 34), line, font=f_b, fill=rgba(TEXT_SECONDARY, pa))

    # Subtle muted honesty note at bottom
    note_a = ease_out_cubic(sub_t(t, 1.8, 0.55)) * fade_out
    draw_text_centered(
        draw, W / 2, 922,
        "Real footage from HyperGAN + ParticleGAN (interactive checkpoint for live browser/games; grounding checkpoint for unseen UI clicks).",
        get_font("sans_medium", 19), rgba(TEXT_MUTED, note_a * 0.95),
    )

    draw_chrome(img, 5, "TAKEAWAY", global_t, top_alpha=0.0)
    return img


# ---------------------------------------------------------------------------
# Scene Registry, Final Concatenation & CLI
# ---------------------------------------------------------------------------

SCENE_ORDER = [
    "v2_01_hook",
    "v2_02_argmax_d",
    "v2_03_learning_curve",
    "v2_04_dino_progression",
    "v2_05_dino_live",
    "v2_06_web_apps",
    "v2_07_minesweeper",
    "v2_08_solitaire",
    "v2_09_failures",
    "v2_10_takeaway",
]

SCENES: Dict[str, Tuple[float, Callable[[int, float], Image.Image], Sequence[float]]] = {
    "v2_01_hook":             (6.0,  frame_v2_01_hook,             (4.2,)),
    "v2_02_argmax_d":         (18.0, frame_v2_02_argmax_d,         (4.5, 10.5, 16.5)),
    "v2_03_learning_curve":   (7.0,  frame_v2_03_learning_curve,   (5.6,)),
    "v2_04_dino_progression": (13.0, frame_v2_04_dino_progression, (4.5, 10.5)),
    "v2_05_dino_live":        (12.0, frame_v2_05_dino_live,        (3.5, 11.2)),
    "v2_06_web_apps":         (22.0, frame_v2_06_web_apps,         (2.2, 7.2, 13.0, 20.4)),
    "v2_07_minesweeper":      (9.0,  frame_v2_07_minesweeper,      (3.0, 6.2)),
    "v2_08_solitaire":        (7.0,  frame_v2_08_solitaire,        (3.5,)),
    "v2_09_failures":         (18.0, frame_v2_09_failures,         (5.0, 9.0, 16.0)),
    "v2_10_takeaway":         (8.0,  frame_v2_10_takeaway,         (5.0,)),
}


def concat_final_video(target_crf: int = 16) -> Path:
    list_path = BUILD_DIR / "concat_list_v2.txt"
    lines = []
    for k in SCENE_ORDER:
        seg = SEGMENTS_DIR / f"{k}.mp4"
        if not seg.exists():
            raise FileNotFoundError(f"Missing segment: {seg}")
        lines.append(f"file '{seg}'")
    list_path.write_text("\n".join(lines) + "\n")

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(list_path),
        "-c:v", "libx264", "-preset", "slow", "-crf", str(target_crf),
        "-pix_fmt", "yuv420p", "-r", str(FPS), "-g", "60",
        "-movflags", "+faststart", "-an",
        str(FINAL_MP4),
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    sz_mb = FINAL_MP4.stat().st_size / (1024 * 1024)
    print(f"[concat] Final v2 MP4 -> {FINAL_MP4} ({sz_mb:.2f} MiB, crf={target_crf}) in {time.time() - t0:.1f}s", flush=True)

    cur = 0.0
    print("[chapters]")
    for k in SCENE_ORDER:
        d = SCENES[k][0]
        m0, s0 = divmod(cur, 60.0)
        m1, s1 = divmod(cur + d, 60.0)
        print(f"  {int(m0):02d}:{s0:04.1f} - {int(m1):02d}:{s1:04.1f}  {k} ({d:.1f}s)")
        cur += d
    return FINAL_MP4


def main() -> None:
    parser = argparse.ArgumentParser(description="Render v2 zero-jargon meetup demo video for unjev.")
    parser.add_argument("--scenes", type=str, default="", help="Comma-separated scene keys to render.")
    parser.add_argument("--all", action="store_true", help="Render all v2 scenes.")
    parser.add_argument("--concat", action="store_true", help="Concatenate all v2 segments into final MP4.")
    parser.add_argument("--workers", type=int, default=16, help="CPU worker count.")
    parser.add_argument("--crf", type=int, default=15, help="Segment encode CRF.")
    parser.add_argument("--final-crf", type=int, default=16, help="Final video encode CRF.")
    args = parser.parse_args()

    keys = list(SCENE_ORDER) if args.all else [k.strip() for k in args.scenes.split(",") if k.strip()]
    for k in keys:
        if k not in SCENES:
            raise SystemExit(f"Unknown scene: {k}")
        dur, fn, ptimes = SCENES[k]
        render_scene_parallel(k, dur, fn, preview_times=ptimes, workers=args.workers, crf=args.crf)

    if args.concat:
        concat_final_video(target_crf=args.final_crf)


if __name__ == "__main__":
    main()
