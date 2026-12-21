#!/usr/bin/env python3
"""Render the 59-second 1080p public release demo video & 720p hero poster for difflabai/unjev.

CPU-only 1920x1080 @ 30fps H.264 (yuv420p +faststart) studio renderer using PIL + numpy + ffmpeg.
All footage is 100% real, unedited model rollouts with explicit per-clip checkpoint attribution:

  0:00 - 0:05  (5.0s)  Hook: Pure-GAN Computer Use Live on NVIDIA NOCA
  0:05 - 0:17 (12.0s)  Live NVIDIA NOCA VM: wait-v6@40k Epiphany form win + arm-a Ubuntu dock -> Terminal
  0:17 - 0:26  (9.0s)  Zero-Shot K=16 argmax D Grounding (ScreenSpot-v2 rescues + wait-v6 metrics)
  0:26 - 0:36 (10.0s)  Zero-Shot Games: Chrome Dino 45/45 win (wait-v6) + 6x6 Minesweeper 50% clear (arm-a)
  0:36 - 0:44  (8.0s)  Live Unseen Playwright Web App: Self-Correcting Form & Clean DONE (wait-v6)
  0:44 - 0:49  (5.0s)  Smooth Pure-GAN Training Stability (assets/eval_stability.png, 0 NaNs, rho=0.97)
  0:49 - 0:55  (6.0s)  Honest POC Limits: Real unedited NOCA click-loop failure & architectural boundaries
  0:55 - 0:59  (4.0s)  Open-Source Release CTA (github.com/difflabai/unjev & hf.co/difflabai/unjev-poc)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Canvas & Palette (Deep Obsidian Slate + High-Contrast Colorblind-Safe Accents)
# ---------------------------------------------------------------------------
W, H = 1920, 1080
FPS = 30

BG = (7, 11, 20)
SURFACE = (14, 21, 37)
BORDER = (36, 50, 78)
BORDER_BRIGHT = (56, 76, 114)

TEXT_PRIMARY = (248, 250, 252)
TEXT_SECONDARY = (182, 196, 218)
TEXT_MUTED = (122, 138, 164)

CYAN = (56, 189, 248)
CYAN_DEEP = (14, 165, 233)
EMERALD = (52, 211, 153)
VIOLET = (167, 139, 250)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)
WHITE = (255, 255, 255)

# ---------------------------------------------------------------------------
# Portable System Font Discovery (ZERO hardcoded user home paths)
# ---------------------------------------------------------------------------
_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_RESOLVED_FONTS: Optional[Dict[str, Optional[Path]]] = None


def _fc_match_path(pattern: str) -> Optional[Path]:
    if not shutil.which("fc-match"):
        return None
    try:
        out = subprocess.check_output(["fc-match", "-f", "%{file}\n", pattern], stderr=subprocess.DEVNULL).decode().strip()
        p = Path(out)
        return p if p.is_file() else None
    except Exception:
        return None


def _first_existing(candidates: Sequence[Path]) -> Optional[Path]:
    for p in candidates:
        if p.is_file():
            return p
    return None


def _discover_fonts() -> Dict[str, Optional[Path]]:
    global _RESOLVED_FONTS
    if _RESOLVED_FONTS is not None:
        return _RESOLVED_FONTS

    user_fonts = Path.home() / ".local" / "share" / "fonts"
    mont = Path("/usr/share/fonts/julietaula-montserrat-fonts")
    lib_sans = Path("/usr/share/fonts/liberation-sans-fonts")
    lib_mono = Path("/usr/share/fonts/liberation-mono-fonts")
    dejavu = Path("/usr/share/fonts/dejavu-sans-fonts")
    dejavu_mono = Path("/usr/share/fonts/dejavu-sans-mono-fonts")
    jbm = user_fonts / "JetBrainsMonoNerd"

    sans_bold_fb = _first_existing([
        mont / "Montserrat-Bold.otf",
        lib_sans / "LiberationSans-Bold.ttf",
        dejavu / "DejaVuSans-Bold.ttf",
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]) or _fc_match_path("sans:bold")

    sans_reg_fb = _first_existing([
        mont / "Montserrat-Regular.otf",
        lib_sans / "LiberationSans-Regular.ttf",
        dejavu / "DejaVuSans.ttf",
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]) or _fc_match_path("sans")

    mono_bold_fb = _first_existing([
        jbm / "JetBrainsMonoNerdFont-Bold.ttf",
        lib_mono / "LiberationMono-Bold.ttf",
        dejavu_mono / "DejaVuSansMono-Bold.ttf",
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    ]) or _fc_match_path("monospace:bold")

    mono_reg_fb = _first_existing([
        jbm / "JetBrainsMonoNerdFont-Regular.ttf",
        lib_mono / "LiberationMono-Regular.ttf",
        dejavu_mono / "DejaVuSansMono.ttf",
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ]) or _fc_match_path("monospace")

    _RESOLVED_FONTS = {
        "sans_black": _first_existing([mont / "Montserrat-Black.otf", mont / "Montserrat-ExtraBold.otf"]) or sans_bold_fb,
        "sans_extrabold": _first_existing([mont / "Montserrat-ExtraBold.otf", mont / "Montserrat-Bold.otf"]) or sans_bold_fb,
        "sans_bold": sans_bold_fb,
        "sans_semibold": _first_existing([mont / "Montserrat-SemiBold.otf"]) or sans_bold_fb,
        "sans_medium": _first_existing([mont / "Montserrat-Medium.otf"]) or sans_reg_fb,
        "sans_regular": sans_reg_fb,
        "mono_extrabold": _first_existing([jbm / "JetBrainsMonoNerdFont-ExtraBold.ttf"]) or mono_bold_fb,
        "mono_bold": mono_bold_fb,
        "mono_semibold": _first_existing([jbm / "JetBrainsMonoNerdFont-SemiBold.ttf"]) or mono_bold_fb,
        "mono_medium": _first_existing([jbm / "JetBrainsMonoNerdFont-Medium.ttf"]) or mono_reg_fb,
        "mono_regular": mono_reg_fb,
    }
    return _RESOLVED_FONTS


def get_font(style: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (style, int(size))
    if key not in _FONT_CACHE:
        p = _discover_fonts().get(style)
        if p is not None and p.is_file():
            _FONT_CACHE[key] = ImageFont.truetype(str(p), int(size))
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


# ---------------------------------------------------------------------------
# Easing & Drawing Primitives
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_back(t: float, s: float = 1.35) -> float:
    t = clamp01(t)
    t1 = t - 1.0
    return 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2)


def sub_t(t: float, start: float, dur: float) -> float:
    if dur <= 0.0:
        return 1.0 if t >= start else 0.0
    return clamp01((t - start) / dur)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rgba(rgb: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(round(clamp01(float(alpha)) * 255)))


_BASE_BG_CACHE: Dict[str, Image.Image] = {}


def make_base_bg(variant: str = "default") -> Image.Image:
    if variant in _BASE_BG_CACHE:
        return _BASE_BG_CACHE[variant].copy()

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[..., 0] = BG[0]
    arr[..., 1] = BG[1]
    arr[..., 2] = BG[2]

    def add_glow(cx: float, cy: float, rx: float, ry: float, color: Tuple[int, int, int], strength: float) -> None:
        d2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        g = np.exp(-1.8 * d2) * strength
        for c in range(3):
            arr[..., c] += g * color[c]

    if variant == "hook":
        add_glow(W * 0.50, H * 0.44, 820, 460, (24, 98, 170), 0.36)
        add_glow(W * 0.20, H * 0.80, 520, 360, (76, 46, 150), 0.22)
        add_glow(W * 0.82, H * 0.22, 480, 320, (16, 130, 112), 0.20)
    elif variant == "failure":
        add_glow(W * 0.50, H * 0.14, 780, 360, (142, 34, 60), 0.24)
        add_glow(W * 0.16, H * 0.82, 520, 360, (124, 74, 22), 0.14)
    else:
        add_glow(W * 0.16, H * 0.15, 660, 400, (22, 82, 148), 0.20)
        add_glow(W * 0.85, H * 0.84, 620, 380, (56, 36, 128), 0.15)

    vx = (xx - W / 2.0) / (W * 0.62)
    vy = (yy - H / 2.0) / (H * 0.62)
    vig = np.clip(1.0 - 0.25 * (vx * vx + vy * vy), 0.66, 1.0)
    arr *= vig[..., None]

    grid_x = np.arange(W) % 48 == 0
    grid_y = np.arange(H) % 48 == 0
    mask = grid_y[:, None] & grid_x[None, :]
    arr[mask] = np.clip(arr[mask] + np.array([15, 21, 34], dtype=np.float32), 0, 255)

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    _BASE_BG_CACHE[variant] = img
    return img.copy()


def text_size(draw: ImageDraw.ImageDraw, text: str, font) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_text_centered(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font, fill: Tuple[int, ...]) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.text((cx - w / 2.0 - bbox[0], cy - h / 2.0 - bbox[1]), text, font=font, fill=fill)


def wrap_lines(draw: ImageDraw.ImageDraw, text: str, font, max_w: int, max_lines: int = 3) -> List[str]:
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
    fill: Tuple[int, int, int, int] = (14, 21, 37, 238),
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
        radius=radius,
        fill=fill,
        outline=outline,
        width=outline_width,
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
    font,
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
            int(round(236 * alpha)),
        )
        bd_c = rgba(accent, 0.68 * alpha)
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
        length = math.hypot(bx - ax, by - ay)
        if length < 1:
            continue
        d = 0.0
        while d < length:
            d2 = min(length, d + dash)
            ld.line(
                [(lerp(ax, bx, d / length), lerp(ay, by, d / length)), (lerp(ax, bx, d2 / length), lerp(ay, by, d2 / length))],
                fill=rgba(color, alpha),
                width=width,
            )
            d += dash + gap
    img.alpha_composite(layer)


def draw_cursor_pointer(img: Image.Image, x: float, y: float, alpha: float = 1.0, scale: float = 1.25) -> None:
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
# Timeline & Unified Chrome (59.0s Total)
# ---------------------------------------------------------------------------
CHAPTERS = [
    (1, "INTRO",              5.0),
    (2, "NVIDIA NOCA LIVE",  12.0),
    (3, "K=16 ARGMAX D",      9.0),
    (4, "ZERO-SHOT GAMES",   10.0),
    (5, "WEB SELF-CORRECT",   8.0),
    (6, "STABILITY",          5.0),
    (7, "HONEST LIMITS",      6.0),
    (8, "OPEN SOURCE",        4.0),
]


def timeline_spans() -> Tuple[float, Dict[int, Tuple[float, float]]]:
    total = sum(d for _, _, d in CHAPTERS)
    spans: Dict[int, Tuple[float, float]] = {}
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
    total_dur, spans = timeline_spans()
    draw = ImageDraw.Draw(img)

    if top_alpha > 0.01:
        bar = Image.new("RGBA", (W, 58), (7, 11, 20, int(196 * top_alpha)))
        bd = ImageDraw.Draw(bar)
        bd.line([(0, 57), (W, 57)], fill=(36, 50, 78, int(150 * top_alpha)), width=1)
        img.alpha_composite(bar, (0, 0))

        draw_glow_dot(img, 46, 29, radius=4.5, color=CYAN, alpha=top_alpha, halo_mult=2.4)
        draw.text((64, 17), "UNJEV-POC", font=get_font("mono_extrabold", 20), fill=rgba(TEXT_PRIMARY, top_alpha))
        draw.line([(204, 16), (204, 42)], fill=rgba(BORDER_BRIGHT, top_alpha), width=2)
        draw.text((222, 19), f"0{ch_num} · {ch_label}", font=get_font("mono_bold", 17), fill=rgba(TEXT_SECONDARY, top_alpha))

        if right_badge is not None:
            btxt, bcol = right_badge
            draw_pill(
                img, W - 40, 11, btxt, get_font("mono_bold", 15), bcol,
                alpha=top_alpha, pad_x=15, pad_y=6, dot=True, anchor="rt",
            )

    if caption:
        cap_h = 80
        cap_y = H - cap_h - 8
        cap_bg = Image.new("RGBA", (W, cap_h), (7, 11, 20, 232))
        cd = ImageDraw.Draw(cap_bg)
        cd.line([(0, 0), (W, 0)], fill=(38, 54, 84, 190), width=1)
        img.alpha_composite(cap_bg, (0, cap_y))
        draw_text_centered(draw, W / 2, cap_y + cap_h / 2, caption, get_font("sans_bold", 25), rgba(TEXT_PRIMARY, 0.98))

    # 8-chapter progress bar
    pb = Image.new("RGBA", (W, 8), (7, 11, 20, 245))
    pd = ImageDraw.Draw(pb)
    gap = 4
    for idx, _, _ in CHAPTERS:
        s0, s1 = spans[idx]
        x0 = int(round((s0 / total_dur) * W)) + (gap // 2 if idx > 1 else 0)
        x1 = int(round((s1 / total_dur) * W)) - (gap // 2 if idx < len(CHAPTERS) else 0)
        pd.rectangle([x0, 1, x1, 7], fill=(28, 39, 64, 225))
        c = ROSE if idx == 7 else (EMERALD if idx == 2 else CYAN)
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
# Pre-Extracted Video Clip Memmap Store (Fast Zero-Copy Across Workers)
# ---------------------------------------------------------------------------
_CTX: Dict[str, object] = {}
_CLIP_CACHE: Dict[str, Tuple[np.memmap, Dict]] = {}
_PNG_CACHE: Dict[Tuple[str, int, int], Image.Image] = {}


def decode_clip_to_memmap(
    src_mp4: Path,
    out_dir: Path,
    name: str,
    *,
    ss: float,
    dur: float,
    crop: Optional[Tuple[int, int, int, int]],
    out_w: int,
    out_h: int,
    target_dur: float,
) -> Path:
    """Decode & crop an MP4 segment into a contiguous RGB24 memmap at 30fps."""
    n_frames = max(1, int(round(target_dur * FPS)))
    speed = dur / max(target_dur, 1e-6)
    vf_parts: List[str] = []
    if crop is not None:
        cw, ch, cx, cy = crop
        vf_parts.append(f"crop={cw}:{ch}:{cx}:{cy}")
    vf_parts.append(f"setpts=PTS/{speed:.6f}")
    vf_parts.append(f"fps={FPS}")
    vf_parts.append(f"scale={out_w}:{out_h}:flags=lanczos")
    vf = ",".join(vf_parts)

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}",
        "-i", str(src_mp4),
        "-vf", vf,
        "-frames:v", str(n_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = out_w * out_h * 3
    actual_n = len(raw) // frame_bytes
    if actual_n == 0:
        raise RuntimeError(f"ffmpeg decoded 0 frames for clip {name} from {src_mp4}")

    arr = np.frombuffer(raw[: actual_n * frame_bytes], dtype=np.uint8).reshape(actual_n, out_h, out_w, 3)
    rgb_path = out_dir / f"{name}.rgb"
    mm = np.memmap(rgb_path, dtype=np.uint8, mode="w+", shape=(actual_n, out_h, out_w, 3))
    mm[:] = arr
    mm.flush()
    meta = {"name": name, "w": out_w, "h": out_h, "n_frames": actual_n, "fps": FPS}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return rgb_path


def get_clip_frame(name: str, local_t: float) -> Image.Image:
    if name not in _CLIP_CACHE:
        clips_dir = Path(str(_CTX["clips_dir"]))
        meta = json.loads((clips_dir / f"{name}.json").read_text(encoding="utf-8"))
        mm = np.memmap(
            clips_dir / f"{name}.rgb",
            dtype=np.uint8,
            mode="r",
            shape=(meta["n_frames"], meta["h"], meta["w"], 3),
        )
        _CLIP_CACHE[name] = (mm, meta)
    mm, meta = _CLIP_CACHE[name]
    idx = max(0, min(meta["n_frames"] - 1, int(round(local_t * meta["fps"]))))
    return Image.fromarray(np.asarray(mm[idx]), mode="RGB")


def load_resized_png(path_str: str, w: int, h: int) -> Image.Image:
    key = (path_str, w, h)
    if key not in _PNG_CACHE:
        _PNG_CACHE[key] = Image.open(path_str).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    return _PNG_CACHE[key]


# ---------------------------------------------------------------------------
# SCENE 01: HOOK (0:00 - 0:05, 5.0s)
# ---------------------------------------------------------------------------
_HOOK_RNG = np.random.default_rng(42)
_HOOK_PTS = np.column_stack([
    _HOOK_RNG.uniform(80, W - 80, 42),
    _HOOK_RNG.uniform(80, H - 100, 42),
    _HOOK_RNG.uniform(-16, 16, 42),
    _HOOK_RNG.uniform(-11, 11, 42),
    _HOOK_RNG.uniform(2.5, 5.0, 42),
    _HOOK_RNG.uniform(0, 2 * math.pi, 42),
])


def frame_01_hook(_idx: int, t: float) -> Image.Image:
    dur = 5.0
    img = make_base_bg("hook")

    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.35, 0.35))

    # Subtle live NOCA VM motion backdrop at low opacity behind the hero title
    bg_clip = get_clip_frame("noca_wait_v6_form", min(7.3, 1.5 + t * 1.0)).resize((W, H), Image.Resampling.BILINEAR)
    bg_clip = bg_clip.filter(ImageFilter.GaussianBlur(radius=14.0)).convert("RGBA")
    bg_clip.putalpha(int(round(36 * fade_out)))
    img.alpha_composite(bg_clip)

    # Floating luminous particle field
    cloud_a = ease_out_cubic(sub_t(t, 0.0, 0.6)) * fade_out
    pts = [((x0 + vx * t) % W, (y0 + vy * t) % H, float(r), float(ph)) for x0, y0, vx, vy, r, ph in _HOOK_PTS]
    ll = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(ll)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
            if d < 185:
                ld.line([(pts[i][0], pts[i][1]), (pts[j][0], pts[j][1])], fill=rgba(CYAN, (1.0 - d / 185.0) * 0.17 * cloud_a), width=1)
    img.alpha_composite(ll)
    for i, (px, py, r, ph) in enumerate(pts):
        col = CYAN if i % 3 != 0 else (EMERALD if i % 2 == 0 else VIOLET)
        draw_glow_dot(img, px, py, radius=r, color=col, alpha=0.45 * (0.55 + 0.45 * math.sin(t * 2.4 + ph)) * cloud_a, halo_mult=2.4)

    draw = ImageDraw.Draw(img)

    # Eyebrow badge
    a_eye = ease_out_cubic(sub_t(t, 0.08, 0.40)) * fade_out
    draw_pill(
        img, W / 2, lerp(210, 186, ease_out_cubic(sub_t(t, 0.08, 0.40))),
        "DIFFLABAI / UNJEV-POC   ·   APACHE-2.0 RESEARCH POC",
        get_font("mono_extrabold", 19), CYAN, alpha=a_eye, pad_x=24, pad_y=10, dot=True, anchor="mt",
    )

    # Hero title
    f_hero = get_font("sans_black", 80)
    a1 = ease_out_cubic(sub_t(t, 0.25, 0.45)) * fade_out
    draw_text_centered(draw, W / 2, lerp(332, 304, ease_out_cubic(sub_t(t, 0.25, 0.45))), "Pure-GAN Computer Use", f_hero, rgba(TEXT_PRIMARY, a1))

    a2 = ease_out_cubic(sub_t(t, 0.48, 0.45)) * fade_out
    draw_text_centered(draw, W / 2, lerp(432, 404, ease_out_cubic(sub_t(t, 0.48, 0.45))), "Live on NVIDIA NOCA", f_hero, rgba(CYAN, a2))

    # 3 crisp metric pills
    pills = [
        ("19.4M Zero-Norm MoE", VIOLET, 0.95),
        ("~5 Actions/Sec Live", EMERALD, 1.25),
        ("0 RL · 0 Supervised Aux Loss", CYAN, 1.55),
    ]
    f_p = get_font("sans_extrabold", 26)
    widths = [text_size(draw, lbl, f_p)[0] + 52 for lbl, _, _ in pills]
    gap = 26
    cx_p = (W - (sum(widths) + gap * 2)) / 2.0
    for (lbl, col, st), pw in zip(pills, widths):
        pa = ease_out_cubic(sub_t(t, st, 0.35)) * fade_out
        py = lerp(575, 545, ease_out_back(sub_t(t, st, 0.42), s=1.15))
        draw_pill(img, cx_p + pw / 2.0, py, lbl, f_p, col, alpha=pa, pad_x=26, pad_y=13, anchor="mm")
        cx_p += pw + gap

    # Clean architecture summary card
    a_card = ease_out_cubic(sub_t(t, 1.95, 0.45)) * fade_out
    if a_card > 0.01:
        cy = lerp(684, 658, ease_out_cubic(sub_t(t, 1.95, 0.45)))
        draw_rounded_card(
            img, (380, cy, W - 380, cy + 126), radius=20,
            fill=(14, 21, 37, int(230 * a_card)),
            outline=rgba(EMERALD, 0.58 * a_card),
            top_accent=rgba(EMERALD, 0.92 * a_card),
        )
        draw_text_centered(
            draw, W / 2, cy + 44,
            "Generator proposes 16 actions  ·  Critic (argmax D) picks the winner",
            get_font("sans_extrabold", 28), rgba(TEXT_PRIMARY, a_card),
        )
        draw_text_centered(
            draw, W / 2, cy + 90,
            "Frozen Hcompany/Holo-3.1-9B QKV attention  ·  ParticleGAN unified_v20  ·  HNDL",
            get_font("mono_medium", 19), rgba(TEXT_SECONDARY, a_card * 0.92),
        )

    draw_chrome(img, 1, "INTRO", t, top_alpha=0.0)
    return img


# ---------------------------------------------------------------------------
# SCENE 02: LIVE NVIDIA NOCA VM (0:05 - 0:17, 12.0s)
#   Sub-beat 2A (0.0..7.5s): wait-v6@40k (exact released checkpoint) Epiphany form win
#   Sub-beat 2B (7.5..12.0s): ParticleStream arm-a@42.5k clean Ubuntu dock -> Terminal launch
# ---------------------------------------------------------------------------
def frame_02_noca_live(_idx: int, t: float) -> Image.Image:
    dur = 12.0
    global_t = 5.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.25))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.30, 0.30))
    vis = fade_in * fade_out

    is_form = t < 7.5
    if is_form:
        lt = t
        svis = ease_out_cubic(sub_t(lt, 0.0, 0.20)) * (1.0 - ease_in_out_cubic(sub_t(lt, 7.25, 0.25))) * vis
        fim = get_clip_frame("noca_wait_v6_form", lt)
        title = "Live NVIDIA NOCA VM — Real Ubuntu Desktop & Epiphany"
        accent = EMERALD if lt >= 5.2 else CYAN
        ckpt_badge = "RELEASED CHECKPOINT · wait-v6 @ 40k"
        prompt_txt = "\"Type 'hello world' into the search box and click Submit\""
        # Step checklist timed to wait_v6_qform.mp4 (ss=4.80, dur=5.00 mapped to 0..7.5s)
        checklist = [
            (0.0, "1. Ground search box (K=16 cloud)", CYAN),
            (0.9, "2. Click input focus (445, 245)", CYAN),
            (2.2, '3. TYPE("hello world")', VIOLET),
            (3.6, "4. Click Submit (449, 314)", EMERALD),
            (4.4, "5. SUBMITTED: hello world (PASS)", EMERALD),
        ]
        meta_lines = [
            ("VM STACK", "Ubuntu 24.04 · Xfce4 · NOCA v0.0.1"),
            ("RESOLUTION", "960×576 native (0 downscale)"),
            ("LATENCY", "~203 ms/step · 0 rejected actions"),
        ]
        caption = "Released unjev-poc (wait-v6@40k) live on NVIDIA NOCA: clicks input, types 'hello world', submits form."
    else:
        lt = t - 7.5
        svis = ease_out_cubic(sub_t(lt, 0.0, 0.22)) * (1.0 - ease_in_out_cubic(sub_t(lt, 4.22, 0.28))) * vis
        fim = get_clip_frame("noca_arm_a_dock", lt)
        title = "Live NVIDIA NOCA VM — Launching Desktop Apps from Dock"
        accent = EMERALD if lt >= 2.2 else CYAN
        ckpt_badge = "PARTICLESTREAM ARM-A · 2-GPU FED"
        prompt_txt = '"Click the Terminal icon on the bottom dock to open the terminal"'
        checklist = [
            (0.0, "1. K=16 cloud clusters on dock", CYAN),
            (0.8, "2. argmax D clicks Terminal (420, 531)", EMERALD),
            (2.2, "3. xfce4-terminal opens live (PASS)", EMERALD),
        ]
        meta_lines = [
            ("VM STACK", "Ubuntu 24.04 · Xfce4 · NOCA v0.0.1"),
            ("CHECKPOINT", "ParticleStream arm-a @ 42.5k"),
            ("LATENCY", "199 ms/step · live shell prompt"),
        ]
        caption = "Live Ubuntu 24.04 desktop control via NOCA HTTP controller: K=16 argmax D launches xfce4-terminal from the dock."

    draw.text((64, 72), title, font=get_font("sans_extrabold", 39), fill=rgba(TEXT_PRIMARY, svis))

    # Huge crisp 1260x756 NOCA VM viewport (exact 5:3 preserving 960x576!)
    vx0, vy0, vw, vh = 64, 144, 1260, 756
    paste_rounded(img, fim, (vx0, vy0), radius=18, alpha=svis, border_color=accent, border_width=3)

    # Floating live status pill placed cleanly in lower corner (never occludes Ubuntu panel/clock!)
    if is_form and lt >= 4.4:
        pa = ease_out_back(sub_t(lt, 4.4, 0.35), s=1.2) * svis
        draw_pill(img, vx0 + vw - 24, vy0 + vh - 64, "LIVE FORM SUBMITTED ✓", get_font("mono_extrabold", 19), EMERALD, alpha=clamp01(pa), pad_x=18, pad_y=9, anchor="rt", solid=True)
    elif (not is_form) and lt >= 2.2:
        pa = ease_out_back(sub_t(lt, 2.2, 0.35), s=1.2) * svis
        draw_pill(img, vx0 + 24, vy0 + vh - 64, "TERMINAL LAUNCHED LIVE ✓", get_font("mono_extrabold", 19), EMERALD, alpha=clamp01(pa), pad_x=18, pad_y=9, anchor="lt", solid=True)

    # Right telemetry card
    rx0, ry0, rx1, ry1 = 1356, 144, 1856, 900
    draw_rounded_card(
        img, (rx0, ry0, rx1, ry1), radius=20,
        fill=(14, 21, 37, int(238 * vis)),
        outline=rgba(accent, 0.60 * vis),
        top_accent=rgba(accent, 0.94 * vis),
    )

    draw_pill(img, rx0 + 22, ry0 + 22, ckpt_badge, get_font("mono_bold", 14), EMERALD if is_form else VIOLET, alpha=svis, pad_x=13, pad_y=6, dot=True)

    # Prompt box
    py0 = ry0 + 68
    draw.rounded_rectangle([rx0 + 22, py0, rx1 - 22, py0 + 114], radius=14, fill=(9, 14, 26, int(240 * svis)), outline=rgba(BORDER_BRIGHT, svis), width=1)
    draw.text((rx0 + 36, py0 + 10), "ZERO-SHOT PROMPT", font=get_font("mono_bold", 13), fill=rgba(TEXT_MUTED, svis))
    f_pr = get_font("sans_bold", 20)
    for li, line in enumerate(wrap_lines(draw, prompt_txt, f_pr, (rx1 - rx0) - 72, max_lines=3)):
        draw.text((rx0 + 36, py0 + 34 + li * 25), line, font=f_pr, fill=rgba(TEXT_PRIMARY, svis))

    # Live actions trace
    ly0 = py0 + 134
    draw.text((rx0 + 24, ly0), "LIVE EXECUTION TRACE", font=get_font("mono_bold", 14), fill=rgba(TEXT_MUTED, svis))
    ry = ly0 + 30
    for st_t, st_lbl, st_col in checklist:
        if lt < st_t:
            continue
        is_latest = all((lt < nt or nt <= st_t) for nt, _, _ in checklist if nt > st_t)
        draw.rounded_rectangle(
            [rx0 + 22, ry, rx1 - 22, ry + 48], radius=11,
            fill=(22, 36, 62, int(235 * svis)) if is_latest else (10, 16, 30, int(195 * svis)),
            outline=rgba(st_col, 0.90 * svis) if is_latest else rgba(BORDER, 0.75 * svis),
            width=2 if is_latest else 1,
        )
        draw.text((rx0 + 36, ry + 13), st_lbl, font=get_font("sans_bold", 18), fill=rgba(st_col, svis))
        ry += 56

    # Bottom VM specs block
    my0 = ry1 - 168
    draw.line([(rx0 + 22, my0 - 12), (rx1 - 22, my0 - 12)], fill=rgba(BORDER, svis), width=1)
    for mi, (mk, mv) in enumerate(meta_lines):
        yy = my0 + mi * 50
        draw.text((rx0 + 24, yy), mk, font=get_font("mono_bold", 12), fill=rgba(TEXT_MUTED, svis))
        draw.text((rx0 + 24, yy + 17), mv, font=get_font("mono_semibold", 16), fill=rgba(TEXT_SECONDARY, svis))

    draw_chrome(
        img, 2, "NVIDIA NOCA LIVE", global_t,
        right_badge=("LIVE UBUNTU 24.04 · K=16 ARGMAX D", EMERALD),
        caption=caption,
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# SCENE 03: ZERO-SHOT K=16 ARGMAX D GROUNDING — SCREENSPOT-V2 (0:17 - 0:26, 9.0s)
# ---------------------------------------------------------------------------
_SS_SLOTS = [
    (0, "Desktop UI", "View world clock"),
    (1, "Web Store",  "Go to OneStopMarket homepage"),
]


def frame_03_screenspot(_idx: int, t: float) -> Image.Image:
    dur = 9.0
    global_t = 17.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.25))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.28, 0.28))
    vis = fade_in * fade_out

    samples = _CTX["screenspot_samples"]
    slot_dur = 4.5
    si = min(len(_SS_SLOTS) - 1, int(t / slot_dur))
    lt = t - si * slot_dur
    sample_idx, app_kind, nice_prompt = _SS_SLOTS[si]
    sp = samples[sample_idx]
    svis = ease_out_cubic(sub_t(lt, 0.0, 0.20)) * (1.0 - ease_in_out_cubic(sub_t(lt, slot_dur - 0.22, 0.22))) * vis

    draw.text((64, 72), "Zero-Shot Grounding: How K=16 argmax D Rescues Misses", font=get_font("sans_extrabold", 39), fill=rgba(TEXT_PRIMARY, vis))

    vx0, vy0, vw, vh = 64, 144, 1240, 744
    raw_im = load_resized_png(sp["raw_png"], vw, vh)

    beat = 1 if lt < 1.55 else (2 if lt < 2.65 else 3)
    lock_t = ease_out_back(sub_t(lt, 2.60, 0.45), s=1.30)
    bcol = EMERALD if beat == 3 else (VIOLET if beat == 2 else CYAN)

    paste_rounded(img, raw_im, (vx0, vy0), radius=18, alpha=svis, border_color=bcol, border_width=3)

    # Target bounding box
    gx0, gy0, gx1, gy1 = sp["gt_bbox_norm"]
    gt_rect = (vx0 + gx0 * vw, vy0 + gy0 * vh, vx0 + gx1 * vw, vy0 + gy1 * vh)
    gt_a = ease_out_cubic(sub_t(lt, 0.15, 0.30)) * svis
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

    pop_prog = sub_t(lt, 0.60, 0.85)
    for pi, p in enumerate(parts):
        px = vx0 + p["x"] * vw
        py = vy0 + p["y"] * vh
        if pi == k1_idx:
            k1_a = ease_out_cubic(sub_t(lt, 0.25, 0.28)) * svis
            if k1_a > 0.01:
                kl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                kd = ImageDraw.Draw(kl)
                r_m = 14
                kd.ellipse([px - r_m, py - r_m, px + r_m, py + r_m], fill=rgba(ROSE, 0.28 * k1_a), outline=rgba(ROSE, k1_a), width=3)
                kd.line([(px - 7, py - 7), (px + 7, py + 7)], fill=rgba(ROSE, k1_a), width=3)
                kd.line([(px - 7, py + 7), (px + 7, py - 7)], fill=rgba(ROSE, k1_a), width=3)
                img.alpha_composite(kl)
                lx = px + 22 if px < vx0 + vw - 240 else px - 185
                draw_pill(img, lx, py - 15, "K=1 miss", get_font("mono_bold", 15), ROSE, alpha=k1_a, pad_x=11, pad_y=5)
            continue
        if pi == win_idx:
            continue
        pa = ease_out_cubic(clamp01((pop_prog * 16.0 - pi) / 2.0)) * svis
        if pa > 0.01:
            nd = (p["d_score"] - d_min) / d_span
            score_w = 0.25 + 0.75 * nd if beat >= 2 else 0.85
            rad = (4.5 + 3.0 * nd) if beat >= 2 else 5.2
            col_p = CYAN if (beat == 1 or p["in_bbox"]) else (110, 148, 200)
            draw_glow_dot(img, px, py, radius=rad, color=col_p, alpha=score_w * pa, halo_mult=2.4)

    wp = parts[win_idx]
    wx, wy = vx0 + wp["x"] * vw, vy0 + wp["y"] * vh
    w_a = ease_out_cubic(sub_t(lt, 1.15, 0.30)) * svis
    if w_a > 0.01:
        draw_glow_dot(img, wx, wy, radius=8.0 if lock_t > 0.1 else 5.5, color=AMBER if lock_t > 0.1 else CYAN, alpha=w_a, halo_mult=2.8)
    if lock_t > 0.02:
        la = clamp01(lock_t) * svis
        rr = lerp(44, 19, clamp01(lock_t))
        cl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cl)
        cd.ellipse([wx - rr, wy - rr, wx + rr, wy + rr], outline=rgba(EMERALD, la), width=4)
        cd.ellipse([wx - rr - 5, wy - rr - 5, wx + rr + 5, wy + rr + 5], outline=rgba(AMBER, 0.85 * la), width=2)
        cd.line([(wx - rr - 10, wy), (wx + rr + 10, wy)], fill=rgba(EMERALD, la), width=3)
        cd.line([(wx, wy - rr - 10), (wx, wy + rr + 10)], fill=rgba(EMERALD, la), width=3)
        img.alpha_composite(cl)
        tx = wx + 30 if wx < vx0 + vw - 260 else wx - 230
        ty = wy - 18 if wy > vy0 + 60 else wy + 24
        draw_pill(img, tx, ty, "argmax D rescue ✓", get_font("mono_extrabold", 15), EMERALD, alpha=la, pad_x=13, pad_y=6, solid=True)

    # Right explainer card
    rx0, ry0, rx1, ry1 = 1336, 144, 1856, 888
    draw_rounded_card(
        img, (rx0, ry0, rx1, ry1), radius=20,
        fill=(14, 21, 37, int(238 * vis)),
        outline=rgba(bcol, 0.58 * vis),
        top_accent=rgba(bcol, 0.94 * vis),
    )

    draw_pill(img, rx0 + 22, ry0 + 20, f"UNSEEN {app_kind.upper()} ({si + 1}/2)", get_font("mono_bold", 14), VIOLET, alpha=svis, pad_x=13, pad_y=5, dot=True)
    py_q = ry0 + 62
    draw.rounded_rectangle([rx0 + 22, py_q, rx1 - 22, py_q + 92], radius=14, fill=(9, 14, 26, int(242 * svis)), outline=rgba(BORDER_BRIGHT, svis), width=1)
    draw.text((rx0 + 36, py_q + 10), "SCREENSPOT-V2 INSTRUCTION", font=get_font("mono_bold", 12), fill=rgba(TEXT_MUTED, svis))
    for li, line in enumerate(wrap_lines(draw, f'"{nice_prompt}"', get_font("sans_extrabold", 22), (rx1 - rx0) - 72, max_lines=2)):
        draw.text((rx0 + 36, py_q + 32 + li * 27), line, font=get_font("sans_extrabold", 22), fill=rgba(TEXT_PRIMARY, svis))

    steps_ui = [
        (1, "1. Propose 16 clicks", "Zero-Norm MoE Generator samples K=16", CYAN),
        (2, "2. Score each with D", "fwAD-exact Critic scores all 16 actions", VIOLET),
        (3, "3. Pick argmax D", "Rescues K=1 miss onto target bbox!", EMERALD),
    ]
    sy = py_q + 108
    for b_num, title_s, sub_s, col_s in steps_ui:
        active = beat == b_num
        done = beat > b_num
        bg_c = (22, 34, 60, int(240 * svis)) if active else (10, 16, 28, int(195 * svis))
        bd_c = rgba(col_s, 0.92 * svis) if active else rgba(col_s if done else BORDER, 0.45 * svis)
        draw.rounded_rectangle([rx0 + 22, sy, rx1 - 22, sy + 72], radius=12, fill=bg_c, outline=bd_c, width=2 if active else 1)
        draw.text((rx0 + 36, sy + 11), title_s, font=get_font("sans_extrabold", 20), fill=rgba(col_s if (active or done) else TEXT_MUTED, svis))
        draw.text((rx0 + 36, sy + 40), sub_s, font=get_font("sans_medium", 16), fill=rgba(TEXT_PRIMARY if active else TEXT_SECONDARY, svis))
        sy += 82

    # Score bars
    cy_b = sy + 8
    draw.text((rx0 + 24, cy_b), "CRITIC D SCORES (16 CANDIDATES)", font=get_font("mono_bold", 13), fill=rgba(TEXT_SECONDARY, svis))
    sorted_p = sorted(parts, key=lambda p: p["d_score"], reverse=True)
    bar_prog = ease_out_cubic(sub_t(lt, 1.55, 0.85))
    bx0, by0_b = rx0 + 24, cy_b + 26
    bw_max = 335
    for ri, p in enumerate(sorted_p[:12]):
        by_r = by0_b + ri * 14
        is_w = p["idx"] == win_idx
        is_k1 = p["idx"] == k1_idx
        nv = 0.14 + 0.86 * ((p["d_score"] - d_min) / d_span)
        bw = nv * bw_max * bar_prog
        bc = EMERALD if is_w else (ROSE if is_k1 else (CYAN if p["in_bbox"] else (70, 90, 124)))
        if bw > 2:
            draw.rounded_rectangle([bx0, by_r, bx0 + bw, by_r + 9], radius=4, fill=rgba(bc, (0.98 if is_w else 0.82) * svis))
        if bar_prog > 0.5:
            if is_w:
                draw.text((bx0 + bw + 10, by_r - 3), "argmax D ✓", font=get_font("mono_bold", 13), fill=rgba(EMERALD, svis))
            elif is_k1:
                draw.text((bx0 + bw + 10, by_r - 3), "K=1 miss", font=get_font("mono_bold", 13), fill=rgba(ROSE, svis))

    # Honest checkpoint attribution footer inside card
    draw.line([(rx0 + 22, ry1 - 92), (rx1 - 22, ry1 - 92)], fill=rgba(BORDER, vis), width=1)
    draw.text((rx0 + 24, ry1 - 78), "unjev-poc (wait-v6@40k) ScreenSpot-v2:", font=get_font("mono_bold", 13), fill=rgba(TEXT_MUTED, vis))
    draw.text((rx0 + 24, ry1 - 56), "57.2% K=1 -> 65.0% K=16D · 71.7% pass@16", font=get_font("mono_extrabold", 15), fill=rgba(EMERALD, vis))
    draw.text((rx0 + 24, ry1 - 31), "Visualized rescue cloud: wait-v5@35k (71.5% K=16D)", font=get_font("sans_medium", 14), fill=rgba(TEXT_MUTED, vis))

    draw_chrome(
        img, 3, "K=16 ARGMAX D", global_t,
        right_badge=("SCREENSPOT-V2 · 65.0% K=16D / 71.7% PASS@16", CYAN),
        caption="Zero-shot ScreenSpot-v2: Generator proposes 16 clicks and Critic argmax D rescues K=1 misses (+7.8 pp on unjev-poc).",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# SCENE 04: ZERO-SHOT GAMES — CHROME DINO (5.5s) + 6x6 MINESWEEPER (4.5s) (0:26 - 0:36, 10.0s)
# ---------------------------------------------------------------------------
def frame_04_games(_idx: int, t: float) -> Image.Image:
    dur = 10.0
    global_t = 26.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.25))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.28, 0.28))
    vis = fade_in * fade_out

    is_dino = t < 5.5
    if is_dino:
        lt = t
        svis = ease_out_cubic(sub_t(lt, 0.0, 0.20)) * (1.0 - ease_in_out_cubic(sub_t(lt, 5.25, 0.25))) * vis
        steps = _CTX["dino_steps"]
        fim = get_clip_frame("dino_win", lt)
        sidx = min(len(steps) - 1, int(clamp01(lt / 5.35) * len(steps)))
        cur = steps[sidx]

        draw.text((64, 72), "Zero-Shot Chrome Dino — Never Trained on This Game", font=get_font("sans_extrabold", 40), fill=rgba(TEXT_PRIMARY, svis))

        vx0, vy0 = 64, 144
        paste_rounded(img, fim, (vx0, vy0), radius=18, alpha=svis, border_color=EMERALD, border_width=3)
        if sidx >= 42:
            wa = ease_out_back(sub_t(lt, 4.7, 0.35), s=1.2) * svis
            draw_pill(img, vx0 + 630, vy0 + 400, "45/45 SURVIVED  ·  4 OBSTACLES CLEARED ✓", get_font("mono_extrabold", 21), EMERALD, alpha=clamp01(wa), pad_x=20, pad_y=10, anchor="mm", solid=True)

        rx0, ry0, rx1, ry1 = 1356, 144, 1856, 900
        draw_rounded_card(img, (rx0, ry0, rx1, ry1), radius=20, fill=(14, 21, 37, int(238 * svis)), outline=rgba(EMERALD, 0.58 * svis), top_accent=rgba(EMERALD, 0.94 * svis))
        draw_pill(img, rx0 + 22, ry0 + 22, "RELEASED · wait-v6 @ 40k", get_font("mono_bold", 14), EMERALD, alpha=svis, pad_x=13, pad_y=6, dot=True)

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
        draw_pill(img, (rx0 + rx1) / 2, ry0 + 114, big_act, get_font("mono_extrabold", 36), big_col, alpha=svis, pad_x=36, pad_y=15, anchor="mm", solid=sol)

        hud = cur.get("hud_stats", {})
        sy = ry0 + 184
        for lbl, val, col in [
            ("SCORE", f"{hud.get('Score', 0)}", EMERALD),
            ("OBSTACLES CLEARED", f"{hud.get('Cleared', 0)} of 4", CYAN),
            ("ZERO-SHOT RECORD", "2 / 3 Wins (66.7%)", VIOLET),
        ]:
            draw.rounded_rectangle([rx0 + 22, sy, rx1 - 22, sy + 92], radius=14, fill=(9, 14, 26, int(235 * svis)), outline=rgba(BORDER, svis), width=1)
            draw.text((rx0 + 40, sy + 12), lbl, font=get_font("mono_bold", 13), fill=rgba(TEXT_MUTED, svis))
            draw.text((rx0 + 40, sy + 35), val, font=get_font("mono_extrabold", 34), fill=rgba(col, svis))
            sy += 106

        # Live WAIT vs JUMP rhythm bar
        ty = sy + 10
        draw.text((rx0 + 24, ty), "LIVE TIMING RHYTHM (AMBER=WAIT, GREEN/CYAN=JUMP)", font=get_font("mono_bold", 12), fill=rgba(TEXT_SECONDARY, svis))
        bar_w = (rx1 - rx0 - 48) / 45.0
        for k_i in range(45):
            bx = rx0 + 24 + k_i * bar_w
            if k_i <= sidx:
                sk = steps[k_i]
                ak = sk["action"]["type"].lower()
                bk = sk.get("badge", "")
                ck = AMBER if ak == "wait" else (EMERALD if "CLEARED" in bk else CYAN)
                bh = 58 if "CLEARED" in bk else (40 if ak == "click" else 24)
                draw.rounded_rectangle([bx, ty + 96 - bh, bx + bar_w - 2, ty + 96], radius=2, fill=rgba(ck, svis))
            else:
                draw.rounded_rectangle([bx, ty + 86, bx + bar_w - 2, ty + 96], radius=2, fill=rgba(BORDER, 0.50 * svis))

        draw_chrome(
            img, 4, "ZERO-SHOT GAMES", global_t,
            right_badge=("ZERO-SHOT CHROME DINO · 2/3 WINS", EMERALD),
            caption="Never trained on Chrome Dino: wait-v6@40k learns WAIT-vs-JUMP timing zero-shot (45/45 survived, score 850).",
            top_alpha=vis,
        )
    else:
        lt = t - 5.5
        svis = ease_out_cubic(sub_t(lt, 0.0, 0.22)) * (1.0 - ease_in_out_cubic(sub_t(lt, 4.22, 0.28))) * vis
        fim = get_clip_frame("minesweeper_arm_a", lt)

        draw.text((64, 72), "Zero-Shot 6x6 Minesweeper — Safe Frontier Sweeping", font=get_font("sans_extrabold", 40), fill=rgba(TEXT_PRIMARY, svis))

        vx0, vy0 = 64, 144
        paste_rounded(img, fim, (vx0, vy0), radius=18, alpha=svis, border_color=CYAN, border_width=3)

        rx0, ry0, rx1, ry1 = 1356, 144, 1856, 900
        draw_rounded_card(img, (rx0, ry0, rx1, ry1), radius=20, fill=(14, 21, 37, int(238 * svis)), outline=rgba(CYAN, 0.58 * svis), top_accent=rgba(CYAN, 0.94 * svis))
        draw_pill(img, rx0 + 22, ry0 + 22, "PARTICLESTREAM ARM-A · 42.5K", get_font("mono_bold", 14), VIOLET, alpha=svis, pad_x=13, pad_y=6, dot=True)

        cy = ry0 + 82
        for big, sub, col in [
            ("50% Cleared", "4 safe frontier reveals on 6x6 board (ParticleStream arm-a)", EMERALD),
            ("0 Mines Hit", "Zero mines detonated across all 10 games (both wait-v6 & arm-a)", CYAN),
            ("Honest Limit", "Explores frontier safely, but does not deduce full number logic yet", AMBER),
        ]:
            draw.rounded_rectangle([rx0 + 22, cy, rx1 - 22, cy + 166], radius=16, fill=(9, 14, 26, int(235 * svis)), outline=rgba(col, 0.45 * svis), width=2)
            draw.text((rx0 + 42, cy + 22), big, font=get_font("sans_extrabold", 33), fill=rgba(col, svis))
            f_s = get_font("sans_semibold", 19)
            for li, line in enumerate(wrap_lines(draw, sub, f_s, (rx1 - rx0) - 84, max_lines=3)):
                draw.text((rx0 + 42, cy + 74 + li * 26), line, font=f_s, fill=rgba(TEXT_SECONDARY, svis))
            cy += 186

        draw_chrome(
            img, 4, "ZERO-SHOT GAMES", global_t,
            right_badge=("ZERO-SHOT MINESWEEPER · 0 MINES HIT", CYAN),
            caption="Zero-shot 6x6 Minesweeper (ParticleStream arm-a): clears 50% of safe tiles with 0 mines hit (wait-v6: 0/10 mines hit).",
            top_alpha=vis,
        )
    return img


# ---------------------------------------------------------------------------
# SCENE 05: LIVE UNSEEN PLAYWRIGHT WEB APP SELF-CORRECTION (0:36 - 0:44, 8.0s)
# ---------------------------------------------------------------------------
def _form_step_label(step_idx: int) -> Tuple[str, Tuple[int, int, int]]:
    mapping = [
        ("Click Access Code (wrong box)", AMBER),
        ('Type "vermillion\' in..." (typo)', AMBER),
        ("Self-corrects -> clicks Tag box!", VIOLET),
        ('Type "vermillion"', CYAN),
        ("Adjusts aim near Save", AMBER),
        ("Click Save (goal met!)", EMERALD),
        ("Emits DONE() — stops cleanly!", EMERALD),
    ]
    if step_idx < len(mapping):
        return mapping[step_idx]
    return ("DONE() — stops cleanly!", EMERALD)


def frame_05_playwright(_idx: int, t: float) -> Image.Image:
    dur = 8.0
    global_t = 36.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.25))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.28, 0.28))
    vis = fade_in * fade_out

    ep = _CTX["chromium_self_correct"]
    steps = ep["steps"]
    n_steps = len(steps)
    hold_dur = 1.2
    act_total = dur - hold_dur
    step_dur = act_total / n_steps

    draw.text((64, 72), "Live Unseen Chromium Web App — Self-Correction & DONE", font=get_font("sans_extrabold", 39), fill=rgba(TEXT_PRIMARY, vis))

    vx0, vy0, vw, vh = 64, 144, 1260, 756
    is_final_hold = t >= act_total
    if is_final_hold:
        cur_idx = n_steps - 1
        u = 1.0
        browser_im = load_resized_png(ep["raw_final_png"], vw, vh)
    else:
        cur_idx = min(n_steps - 1, int(t / step_dur))
        u = (t - cur_idx * step_dur) / step_dur
        st = steps[cur_idx]
        browser_im = load_resized_png(st["before_raw_png"], vw, vh) if u < 0.56 else load_resized_png(st["after_raw_png"], vw, vh)

    bcol = EMERALD if is_final_hold else VIOLET
    paste_rounded(img, browser_im, (vx0, vy0), radius=18, alpha=vis, border_color=bcol, border_width=3)

    if not is_final_hold:
        st = steps[cur_idx]
        ac = st["action"]
        at = ac["type"].lower()
        if at == "click":
            pa = ease_out_cubic(sub_t(u, 0.04, 0.20)) * (1.0 - sub_t(u, 0.62, 0.18)) * vis
            if pa > 0.01:
                for p in st.get("k16_particles", []):
                    if p["type"].lower() == "click":
                        draw_glow_dot(img, vx0 + p["x"] * vw, vy0 + p["y"] * vh, radius=4.0, color=CYAN, alpha=0.72 * pa, halo_mult=2.2)
            tx, ty = vx0 + ac["x"] * vw, vy0 + ac["y"] * vh
            prev_x, prev_y = vx0 + vw * 0.50, vy0 + vh * 0.55
            for pi in range(cur_idx - 1, -1, -1):
                if steps[pi]["action"]["type"].lower() == "click":
                    prev_x = vx0 + steps[pi]["action"]["x"] * vw
                    prev_y = vy0 + steps[pi]["action"]["y"] * vh
                    break
            gl = ease_out_cubic(sub_t(u, 0.02, 0.34))
            cx, cy = lerp(prev_x, tx, gl), lerp(prev_y, ty, gl)
            rip = sub_t(u, 0.34, 0.36)
            if 0.01 < rip < 0.99:
                rr = lerp(12, 46, ease_out_cubic(rip))
                rl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                rc = AMBER if st.get("info_event") == "missed_bbox" else EMERALD
                ImageDraw.Draw(rl).ellipse([tx - rr, ty - rr, tx + rr, ty + rr], outline=rgba(rc, (1.0 - rip) * vis), width=4)
                img.alpha_composite(rl)
            draw_cursor_pointer(img, cx, cy, alpha=vis * (1.0 - sub_t(u, 0.85, 0.15)), scale=1.25)
        elif at == "type":
            txt = ac.get("text", "")
            shown = txt[: max(1, int(round(clamp01(u / 0.55) * len(txt))))]
            pa = ease_out_cubic(sub_t(u, 0.02, 0.18)) * (1.0 - sub_t(u, 0.84, 0.16)) * vis
            draw_pill(img, vx0 + vw / 2, vy0 + vh - 60, f'TYPING:  "{shown}"', get_font("mono_extrabold", 25), VIOLET, alpha=pa, pad_x=24, pad_y=11, anchor="mm")
        elif at == "done":
            pa = ease_out_back(sub_t(u, 0.06, 0.32), s=1.2) * vis
            draw_pill(img, vx0 + vw / 2, vy0 + vh - 60, "EMITS DONE() — STOPS CLEANLY ✓", get_font("mono_extrabold", 25), EMERALD, alpha=clamp01(pa), pad_x=24, pad_y=11, anchor="mm", solid=True)

    if (2 <= cur_idx <= 5) and not is_final_hold:
        draw_pill(img, vx0 + 22, vy0 + 22, "SELF-CORRECTION: catches mistake -> switches to Tag -> saves!", get_font("sans_extrabold", 18), VIOLET, alpha=vis, pad_x=16, pad_y=8, anchor="lt")
    if is_final_hold:
        sa = ease_out_back(sub_t(t - act_total, 0.0, 0.30), s=1.2) * vis
        draw_pill(img, vx0 + vw - 22, vy0 + vh - 66, "STRICT PASS · STOPPED CLEANLY ✓", get_font("mono_extrabold", 21), EMERALD, alpha=clamp01(sa), pad_x=20, pad_y=10, anchor="rt", solid=True)

    # Right checklist card
    rx0, ry0, rx1, ry1 = 1356, 144, 1856, 900
    draw_rounded_card(img, (rx0, ry0, rx1, ry1), radius=20, fill=(14, 21, 37, int(238 * vis)), outline=rgba(bcol, 0.58 * vis), top_accent=rgba(bcol, 0.94 * vis))
    draw_pill(img, rx0 + 20, ry0 + 20, "UNSEEN DARK-MODE APP (OOD_BOTH)", get_font("mono_bold", 14), VIOLET, alpha=vis, pad_x=13, pad_y=6, dot=True)

    iy0 = ry0 + 66
    draw.rounded_rectangle([rx0 + 20, iy0, rx1 - 20, iy0 + 106], radius=14, fill=(9, 14, 26, int(240 * vis)), outline=rgba(BORDER_BRIGHT, vis), width=1)
    draw.text((rx0 + 34, iy0 + 10), "PLAYWRIGHT HOLDOUT INSTRUCTION", font=get_font("mono_bold", 12), fill=rgba(TEXT_MUTED, vis))
    for li, line in enumerate(wrap_lines(draw, f'"{ep["instruction"]}"', get_font("sans_bold", 19), (rx1 - rx0) - 68, max_lines=3)):
        draw.text((rx0 + 34, iy0 + 32 + li * 24), line, font=get_font("sans_bold", 19), fill=rgba(TEXT_PRIMARY, vis))

    ly0 = iy0 + 124
    draw.text((rx0 + 22, ly0), "LIVE STEPS (wait-v6 @ 40k)", font=get_font("mono_bold", 14), fill=rgba(TEXT_MUTED, vis))
    row_y = ly0 + 30
    for si_s in range(n_steps):
        if si_s > cur_idx and not is_final_hold:
            break
        lbl_s, c_s = _form_step_label(si_s)
        is_now = si_s == cur_idx and not is_final_hold
        draw.rounded_rectangle(
            [rx0 + 20, row_y, rx1 - 20, row_y + 42], radius=10,
            fill=(24, 38, 66, int(235 * vis)) if is_now else (10, 16, 30, int(195 * vis)),
            outline=rgba(c_s, 0.90 * vis) if is_now else rgba(BORDER, 0.75 * vis),
            width=2 if is_now else 1,
        )
        draw.text((rx0 + 32, row_y + 10), f"{si_s + 1}. {lbl_s}", font=get_font("sans_bold", 16), fill=rgba(c_s, vis))
        row_y += 48

    draw.line([(rx0 + 20, ry1 - 82), (rx1 - 20, ry1 - 82)], fill=rgba(BORDER, vis), width=1)
    draw.text((rx0 + 22, ry1 - 68), "200-Episode Live Chromium Holdout:", font=get_font("mono_bold", 13), fill=rgba(TEXT_MUTED, vis))
    draw.text((rx0 + 22, ry1 - 44), "56.5% Goal  ·  41.5% Strict DONE  ·  0% Mines", font=get_font("mono_extrabold", 15), fill=rgba(EMERALD, vis))

    draw_chrome(
        img, 5, "WEB SELF-CORRECT", global_t,
        right_badge=("LIVE CHROMIUM · 56.5% GOAL / 41.5% STRICT", EMERALD),
        caption="Unseen dark-mode Chromium app (ood_both): catches its own wrong-field typo, switches to Tag, saves, and emits DONE().",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# SCENE 06: SMOOTH PURE-GAN TRAINING STABILITY (0:44 - 0:49, 5.0s)
# ---------------------------------------------------------------------------
def frame_06_stability(_idx: int, t: float) -> Image.Image:
    dur = 5.0
    global_t = 44.0 + t
    img = make_base_bg("default")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.30))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.30, 0.30))
    vis = fade_in * fade_out

    chart_path = str(_CTX["eval_chart_png"])
    # Preserve exact 1800x862 aspect ratio cleanly centered inside 1920x1080 studio frame!
    cw, ch = 1760, 843
    cx0 = (W - cw) // 2
    cy0 = 78
    chart_im = load_resized_png(chart_path, cw, ch)

    # Smooth subtle slide-up entrance + crisp cyan glow frame (chart is 100% unobstructed!)
    dy = int(round(lerp(22, 0, ease_out_cubic(sub_t(t, 0.0, 0.45)))))
    draw_rounded_card(
        img, (cx0 - 6, cy0 + dy - 6, cx0 + cw + 6, cy0 + dy + ch + 6), radius=20,
        fill=(11, 17, 32, int(245 * vis)),
        outline=rgba(CYAN, 0.65 * vis),
        glow=(CYAN, 0.28 * vis),
    )
    paste_rounded(img, chart_im, (cx0, cy0 + dy), radius=16, alpha=vis)

    draw_chrome(
        img, 6, "STABILITY", global_t,
        right_badge=("160 EVALS · SPEARMAN RHO = 0.972 · 0 NANS", CYAN),
        caption="40,000 pure adversarial steps: smooth monotonic climb with 0 normalization layers, 0 supervised aux loss, and 0 NaNs.",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# SCENE 07: HONEST POC LIMITS — REAL UNEDITED FAILURE (0:49 - 0:55, 6.0s)
# ---------------------------------------------------------------------------
def frame_07_limits(_idx: int, t: float) -> Image.Image:
    dur = 6.0
    global_t = 49.0 + t
    img = make_base_bg("failure")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.25))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.30, 0.30))
    vis = fade_in * fade_out

    draw.text((64, 72), "Honest POC Limits — Real Unedited Failures", font=get_font("sans_extrabold", 40), fill=rgba(TEXT_PRIMARY, vis))

    # Left: Real unedited NOCA VM Ep 2 click-loop failure (rephrased prompt skips TYPE)
    vx0, vy0, vw, vh = 64, 144, 1260, 756
    fim = get_clip_frame("noca_fail_loop", t)
    paste_rounded(img, fim, (vx0, vy0), radius=18, alpha=vis, border_color=ROSE, border_width=3)
    draw_pill(
        img, vx0 + 24, vy0 + vh - 62,
        'REAL FAILURE: "Search for \'hello world\'" -> click loop (skips TYPE)',
        get_font("mono_bold", 16), ROSE, alpha=vis, pad_x=15, pad_y=8, anchor="lt",
    )

    # Right: Transparent Research POC Boundaries card
    rx0, ry0, rx1, ry1 = 1356, 144, 1856, 900
    draw_rounded_card(
        img, (rx0, ry0, rx1, ry1), radius=20,
        fill=(22, 16, 30, int(240 * vis)),
        outline=rgba(ROSE, 0.65 * vis),
        top_accent=rgba(ROSE, 0.95 * vis),
    )

    draw_pill(img, rx0 + 22, ry0 + 22, "RESEARCH POC — NOT FOR PRODUCTION", get_font("mono_extrabold", 14), ROSE, alpha=vis, pad_x=14, pad_y=7, dot=True)

    limits = [
        ("1. Single-Step Desktop Data", "All 17.6k real desktop rows are 1-step CLICK-only -> no desktop DONE stopping yet.", ROSE),
        ("2. Edge Y-Bias & Phrasing", "10-35 px inward bias near extreme screen edges; extractive-only typing sensitive to quotes.", AMBER),
        ("3. Low-Hz & No Visual Memory", "960×576 single frame (~5 FPS), H=4 action-only history, no drag/right-click/hotkeys.", VIOLET),
    ]
    cy = ry0 + 82
    for head, body, col in limits:
        draw.rounded_rectangle([rx0 + 22, cy, rx1 - 22, cy + 168], radius=14, fill=(12, 12, 24, int(235 * vis)), outline=rgba(col, 0.45 * vis), width=2)
        draw.text((rx0 + 38, cy + 18), head, font=get_font("sans_extrabold", 22), fill=rgba(col, vis))
        f_b = get_font("sans_medium", 18)
        for li, line in enumerate(wrap_lines(draw, body, f_b, (rx1 - rx0) - 76, max_lines=3)):
            draw.text((rx0 + 38, cy + 56 + li * 28), line, font=f_b, fill=rgba(TEXT_SECONDARY, vis))
        cy += 184

    draw.text((rx0 + 24, ry1 - 58), "Run strictly inside the isolated NOCA VM container.", font=get_font("mono_bold", 14), fill=rgba(AMBER, vis))

    draw_chrome(
        img, 7, "HONEST LIMITS", global_t,
        right_badge=("RESEARCH POC · UNEDITED FAILURES", ROSE),
        caption="Research POC — not for production: single-step desktop data causes edge Y-bias, prompt sensitivity & no desktop DONE yet.",
        top_alpha=vis,
    )
    return img


# ---------------------------------------------------------------------------
# SCENE 08: OPEN-SOURCE RELEASE CTA (0:55 - 0:59, 4.0s)
# ---------------------------------------------------------------------------
def frame_08_cta(_idx: int, t: float) -> Image.Image:
    dur = 4.0
    global_t = 55.0 + t
    img = make_base_bg("hook")
    draw = ImageDraw.Draw(img)

    fade_in = ease_out_cubic(sub_t(t, 0.0, 0.30))
    fade_out = 1.0 - ease_in_out_cubic(sub_t(t, dur - 0.35, 0.35))
    vis = fade_in * fade_out

    draw_pill(img, W / 2, 124, "APACHE-2.0 OPEN-SOURCE RELEASE", get_font("mono_extrabold", 19), EMERALD, alpha=vis, pad_x=24, pad_y=10, dot=True, anchor="mt")
    draw_text_centered(draw, W / 2, 224, "Try unjev-poc Live on NVIDIA NOCA", get_font("sans_black", 62), rgba(TEXT_PRIMARY, vis))

    # Two bold URL cards side-by-side
    cw, ch = 780, 178
    gap = 48
    x_left = (W - (2 * cw + gap)) // 2
    y_cards = 320

    url_cards = [
        (x_left, "CODE & STANDALONE NOCA VM BRIDGE", "github.com/difflabai/unjev", "Apache-2.0 · Full training, Arena & NOCA container", CYAN, 0.18),
        (x_left + cw + gap, "WEIGHTS, MODEL CARD & EVALS", "huggingface.co/difflabai/unjev-poc", "86.6 MB EMA G+D+Prior bundle · Public QKV cache", EMERALD, 0.34),
    ]
    for cx0, eyebrow, url_txt, desc, col, st in url_cards:
        ca = ease_out_cubic(sub_t(t, st, 0.40)) * fade_out
        if ca <= 0.01:
            continue
        dy = lerp(20, 0, ease_out_cubic(sub_t(t, st, 0.40)))
        draw_rounded_card(
            img, (cx0, y_cards + dy, cx0 + cw, y_cards + dy + ch), radius=22,
            fill=(14, 21, 37, int(242 * ca)),
            outline=rgba(col, 0.72 * ca),
            top_accent=rgba(col, 0.96 * ca),
            glow=(col, 0.32 * ca),
        )
        draw.text((cx0 + 32, y_cards + dy + 26), eyebrow, font=get_font("mono_bold", 15), fill=rgba(TEXT_MUTED, ca))
        draw.text((cx0 + 32, y_cards + dy + 62), url_txt, font=get_font("mono_extrabold", 30), fill=rgba(col, ca))
        draw.text((cx0 + 32, y_cards + dy + 120), desc, font=get_font("sans_semibold", 20), fill=rgba(TEXT_SECONDARY, ca))

    # Built-with ecosystem pills
    eco = [
        ("NVIDIA NOCA (Apache-2.0)", EMERALD),
        ("HyperGAN (MIT)", CYAN),
        ("ParticleGAN unified_v20 (MIT)", VIOLET),
        ("HNDL (MIT)", AMBER),
        ("Holo-3.1-9B (Apache-2.0)", CYAN),
    ]
    f_e = get_font("mono_bold", 18)
    widths = [text_size(draw, lbl, f_e)[0] + 40 for lbl, _ in eco]
    egap = 18
    ex = (W - (sum(widths) + egap * (len(eco) - 1))) / 2.0
    ea = ease_out_cubic(sub_t(t, 0.55, 0.45)) * fade_out
    for (lbl, col), pw in zip(eco, widths):
        draw_pill(img, ex + pw / 2.0, 616, lbl, f_e, col, alpha=ea, pad_x=20, pad_y=10, anchor="mm")
        ex += pw + egap

    # Warm community & compute sponsor invite box
    fa = ease_out_cubic(sub_t(t, 0.85, 0.45)) * fade_out
    if fa > 0.01:
        draw_rounded_card(
            img, (340, 706, W - 340, 846), radius=20,
            fill=(14, 21, 37, int(225 * fa)),
            outline=rgba(VIOLET, 0.55 * fa),
        )
        draw_text_centered(
            draw, W / 2, 754,
            "Contributors & compute sponsors welcome!",
            get_font("sans_extrabold", 32), rgba(TEXT_PRIMARY, fa),
        )
        draw_text_centered(
            draw, W / 2, 804,
            "Next up: multi-step desktop VM trajectories, expanded action spaces & higher-res displays.",
            get_font("sans_medium", 21), rgba(TEXT_SECONDARY, fa),
        )

    draw_chrome(img, 8, "OPEN SOURCE", global_t, top_alpha=0.0)
    return img


# ---------------------------------------------------------------------------
# Hero 1280x720 Demo Poster Generator (<= 300 KiB)
# ---------------------------------------------------------------------------
def render_demo_poster(
    noca_form_frame: Image.Image,
    out_poster: Path,
    stage_poster: Optional[Path] = None,
) -> int:
    pw, ph = 1280, 720
    poster = make_base_bg("hook").resize((pw, ph), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(poster)

    # Right-biased live NOCA VM Epiphany window frame showing "SUBMITTED: hello world" + K=16 cloud!
    vp_w, vp_h = 720, 432
    vp_x, vp_y = pw - vp_w - 40, 152
    vp_im = noca_form_frame.resize((vp_w, vp_h), Image.Resampling.LANCZOS)

    # Subtle glow behind NOCA VM viewport
    draw_rounded_card(
        poster, (vp_x - 6, vp_y - 6, vp_x + vp_w + 6, vp_y + vp_h + 6), radius=18,
        fill=(14, 21, 37, 240),
        outline=rgba(EMERALD, 0.80),
        top_accent=rgba(EMERALD, 0.96),
        glow=(EMERALD, 0.38),
    )
    paste_rounded(poster, vp_im, (vp_x, vp_y), radius=14, alpha=1.0)
    # Place live badge cleanly in lower-left white area (zero overlap with Ubuntu top panel!)
    draw_pill(
        poster, vp_x + 18, vp_y + vp_h - 46,
        "LIVE UBUNTU 24.04 · K=16 ARGMAX D ✓",
        get_font("mono_extrabold", 13), EMERALD, alpha=0.98, pad_x=13, pad_y=6, anchor="lt", solid=True,
    )

    # Sleek translucent Play button tucked cleanly in bottom-right corner (never blocks Submit or K=16 cloud!)
    pcx, pcy = vp_x + vp_w - 60, vp_y + vp_h - 58
    pl = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    pd = ImageDraw.Draw(pl)
    r_play = 36
    pd.ellipse([pcx - r_play - 8, pcy - r_play - 8, pcx + r_play + 8, pcy + r_play + 8], fill=(7, 11, 20, 90))
    pd.ellipse([pcx - r_play, pcy - r_play, pcx + r_play, pcy + r_play], fill=(14, 21, 37, 224), outline=rgba(CYAN, 0.96), width=4)
    tri = [(pcx - 10, pcy - 17), (pcx - 10, pcy + 17), (pcx + 19, pcy)]
    pd.polygon(tri, fill=rgba(WHITE, 0.98))
    poster.alpha_composite(pl)

    # Left hero typography column (x=48..480, generous spacing from NOCA viewport at x=520!)
    draw_pill(poster, 48, 56, "DIFFLABAI / UNJEV-POC  ·  APACHE-2.0", get_font("mono_extrabold", 14), CYAN, pad_x=16, pad_y=7, dot=True)
    draw.text((48, 126), "Pure-GAN", font=get_font("sans_black", 56), fill=rgba(TEXT_PRIMARY, 1.0))
    draw.text((48, 192), "Computer Use", font=get_font("sans_black", 52), fill=rgba(TEXT_PRIMARY, 1.0))
    draw.text((48, 256), "on NVIDIA NOCA", font=get_font("sans_black", 44), fill=rgba(CYAN, 1.0))

    draw.line([(48, 336), (446, 336)], fill=rgba(BORDER_BRIGHT, 0.9), width=2)

    bullets = [
        ("19.4M Zero-Norm MoE", "Pure 2-loss ParticleGAN · 0 aux loss", CYAN),
        ("~5 Actions/Sec Live", "K=16 candidates -> Critic argmax D", EMERALD),
        ("Zero-Shot Transfer", "NOCA VM · Dino · Minesweeper · Web", VIOLET),
    ]
    by = 362
    for b_head, b_sub, b_col in bullets:
        draw_glow_dot(poster, 60, by + 13, radius=5.0, color=b_col, alpha=0.95, halo_mult=2.2)
        draw.text((80, by), b_head, font=get_font("sans_extrabold", 21), fill=rgba(TEXT_PRIMARY, 0.98))
        draw.text((80, by + 27), b_sub, font=get_font("sans_medium", 16), fill=rgba(TEXT_SECONDARY, 0.92))
        by += 68

    # Bottom bar with duration pill
    draw_pill(poster, 48, 606, "WATCH 0:59 LIVE DEMO", get_font("mono_extrabold", 16), CYAN, pad_x=20, pad_y=10, solid=True)
    draw.text((316, 616), "RESEARCH POC · ZERO RL · ZERO NORMS", font=get_font("mono_bold", 14), fill=rgba(TEXT_MUTED, 0.95))

    # Top-right subtle brand tag
    draw.text((pw - 44, 62), "github.com/difflabai/unjev", font=get_font("mono_bold", 16), fill=rgba(TEXT_SECONDARY, 0.92), anchor="rt")
    draw.text((pw - 44, 88), "huggingface.co/difflabai/unjev-poc", font=get_font("mono_bold", 15), fill=rgba(EMERALD, 0.92), anchor="rt")

    out_poster.parent.mkdir(parents=True, exist_ok=True)
    # Save quantized-free crisp RGB PNG; if > 290 KiB, apply gentle 256-color perceptual palette fallback only if needed
    rgb = poster.convert("RGB")
    rgb.save(out_poster, format="PNG", optimize=True, compress_level=9)
    if out_poster.stat().st_size > 295 * 1024:
        rgb.quantize(colors=256, method=Image.Quantize.FASTOCTREE).save(
            out_poster, format="PNG", optimize=True, compress_level=9
        )

    if stage_poster is not None:
        stage_poster.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_poster, stage_poster)
    return int(out_poster.stat().st_size)


# ---------------------------------------------------------------------------
# Parallel Frame Worker & Master Render Pipeline
# ---------------------------------------------------------------------------
SCENES: List[Tuple[str, float, Callable[[int, float], Image.Image]]] = [
    ("01_hook",        5.0,  frame_01_hook),
    ("02_noca_live",  12.0,  frame_02_noca_live),
    ("03_screenspot",  9.0,  frame_03_screenspot),
    ("04_games",      10.0,  frame_04_games),
    ("05_playwright",  8.0,  frame_05_playwright),
    ("06_stability",   5.0,  frame_06_stability),
    ("07_limits",      6.0,  frame_07_limits),
    ("08_cta",         4.0,  frame_08_cta),
]


def _init_worker(ctx: Dict[str, object]) -> None:
    _CTX.clear()
    _CTX.update(ctx)


def _render_frame_bytes(scene_idx: int, f_idx: int, local_t: float) -> bytes:
    fn = SCENES[scene_idx][2]
    im = fn(f_idx, local_t)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im.tobytes()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Render 59s 1080p public release demo video & hero poster for unjev.")
    parser.add_argument("--runs-dir", type=Path, default=repo_root / "runs", help="Directory containing trained run artifacts & demo_video captures.")
    parser.add_argument("--demos-dir", type=Path, default=repo_root / "demos", help="Directory containing demos/hypergan_particlestream_unjev_demo.mp4.")
    parser.add_argument("--noca-dir", type=Path, default=Path("/tmp/noca-live-test"), help="Directory containing live NOCA VM MP4 captures.")
    parser.add_argument("--eval-chart", type=Path, default=repo_root / "assets" / "eval_stability.png", help="Path to rendered eval_stability.png.")
    parser.add_argument("--out-mp4", type=Path, default=Path("/tmp/unjev-release-staging/hf-unjev-poc/assets/demo.mp4"), help="Output 1080p MP4 path.")
    parser.add_argument("--out-poster", type=Path, default=repo_root / "assets" / "demo_poster.png", help="Output 720p poster PNG path.")
    parser.add_argument("--stage-poster", type=Path, default=Path("/tmp/unjev-release-staging/hf-unjev-poc/assets/demo_poster.png"), help="Optional staging copy of poster PNG.")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory to save one PNG keyframe per scene for visual audit.")
    parser.add_argument("--poster-only", action="store_true", help="Only render the 720p hero poster PNG and exit.")
    parser.add_argument("--workers", type=int, default=16, help="Parallel CPU render worker processes.")
    parser.add_argument("--crf", type=int, default=22, help="H.264 CRF quality (20-23 yields ~6-12 MB for 59s 1080p).")
    args = parser.parse_args()

    # Validate required input media
    noca_v6_qform = args.noca_dir / "wait_v6_qform.mp4"
    noca_arm_a_suite = args.noca_dir / "arm_a_suite.mp4"
    noca_arm_a_qform = args.noca_dir / "arm_a_qform.mp4"
    dino_mp4 = args.runs_dir / "unjev-md-9b-holo-fullres610-moonshot-wait-v6" / "arena" / "step40000" / "videos" / "dino.mp4"
    dino_summary = args.runs_dir / "unjev-md-9b-holo-fullres610-moonshot-wait-v6" / "arena" / "step40000" / "arena_summary.json"
    ms_demo_mp4 = args.demos_dir / "hypergan_particlestream_unjev_demo.mp4"
    ss_manifest = args.runs_dir / "demo_video" / "captures" / "screenspot_k16" / "manifest.json"
    cr_ep_json = args.runs_dir / "demo_video" / "captures" / "chromium" / "win_form_submit_ood" / "episode.json"

    for req in (noca_v6_qform, noca_arm_a_suite, noca_arm_a_qform, dino_mp4, dino_summary, ms_demo_mp4, ss_manifest, cr_ep_json, args.eval_chart):
        if not req.is_file():
            raise SystemExit(f"Missing required media input: {req}")

    # Load JSON metadata once
    ss_samples = json.loads(ss_manifest.read_text(encoding="utf-8"))["samples"]
    cr_ep = json.loads(cr_ep_json.read_text(encoding="utf-8"))
    arena_d = json.loads(dino_summary.read_text(encoding="utf-8"))
    dino_steps = next(ep["steps"] for ep in arena_d["suites"]["dino"]["episodes"] if ep["episode_id"] == "dino_seed0")

    t_start = time.time()
    with tempfile.TemporaryDirectory(prefix="unjev_release_demo_") as tmp_str:
        clips_dir = Path(tmp_str)
        print("[prep] Decoding & cropping source MP4 clips to fast RGB memmaps...", flush=True)
        # Inner 960x576 viewport in 1280x720 Arena/NOCA videos is strictly at (x=160, y=62)
        decode_clip_to_memmap(
            noca_v6_qform, clips_dir, "noca_wait_v6_form",
            ss=4.80, dur=5.00, crop=(960, 576, 160, 62), out_w=1260, out_h=756, target_dur=7.50,
        )
        decode_clip_to_memmap(
            noca_arm_a_suite, clips_dir, "noca_arm_a_dock",
            ss=8.95, dur=3.00, crop=(960, 576, 160, 62), out_w=1260, out_h=756, target_dur=4.50,
        )
        decode_clip_to_memmap(
            noca_arm_a_qform, clips_dir, "noca_fail_loop",
            ss=11.40, dur=6.60, crop=(960, 576, 160, 62), out_w=1260, out_h=756, target_dur=6.00,
        )
        decode_clip_to_memmap(
            dino_mp4, clips_dir, "dino_win",
            ss=3.00, dur=34.67, crop=(960, 576, 160, 62), out_w=1260, out_h=756, target_dur=5.50,
        )
        decode_clip_to_memmap(
            ms_demo_mp4, clips_dir, "minesweeper_arm_a",
            ss=21.80, dur=10.80, crop=(876, 532, 22, 64), out_w=1260, out_h=756, target_dur=4.50,
        )

        ctx: Dict[str, object] = {
            "clips_dir": str(clips_dir),
            "screenspot_samples": ss_samples,
            "chromium_self_correct": cr_ep,
            "dino_steps": dino_steps,
            "eval_chart_png": str(args.eval_chart.resolve()),
        }
        _init_worker(ctx)

        # Render 720p hero poster using the crisp "SUBMITTED: hello world" + K=16 cloud frame (t=5.65s of noca_wait_v6_form)
        poster_src = get_clip_frame("noca_wait_v6_form", 5.65)
        poster_bytes = render_demo_poster(poster_src, args.out_poster, args.stage_poster)
        print(f"[poster] Wrote {args.out_poster} ({poster_bytes / 1024:.1f} KiB)", flush=True)
        if args.poster_only:
            return

        # Stream all 59.0s (1,770 frames) straight to libx264 MP4
        args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        if args.preview_dir is not None:
            args.preview_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf),
            "-pix_fmt", "yuv420p", "-g", "60", "-movflags", "+faststart", "-an",
            str(args.out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        chunk = max(args.workers * 2, 32)
        total_frames = 0
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(ctx,)
        ) as ex:
            for s_idx, (s_name, s_dur, _fn) in enumerate(SCENES):
                n_f = int(round(s_dur * FPS))
                preview_idxs = {int(round(frac * (n_f - 1))) for frac in (0.35, 0.78)} if args.preview_dir else set()
                st0 = time.time()
                for base in range(0, n_f, chunk):
                    end = min(n_f, base + chunk)
                    futs = [ex.submit(_render_frame_bytes, s_idx, fi, fi / FPS) for fi in range(base, end)]
                    for fi, fut in zip(range(base, end), futs):
                        raw = fut.result()
                        proc.stdin.write(raw)
                        if args.preview_dir is not None and fi in preview_idxs:
                            Image.frombytes("RGB", (W, H), raw).save(
                                args.preview_dir / f"{s_name}_f{fi:04d}_t{fi/FPS:.1f}s.png"
                            )
                total_frames += n_f
                print(f"[scene] {s_name:16s}: {n_f:4d}f ({s_dur:4.1f}s) rendered in {time.time() - st0:.1f}s", flush=True)

        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding release demo MP4")

    sz_mb = args.out_mp4.stat().st_size / (1024 * 1024)
    print(
        f"[done] Rendered {args.out_mp4} ({total_frames}f, {total_frames/FPS:.1f}s, {sz_mb:.2f} MiB) "
        f"in {time.time() - t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
