"""HyperGAN Observatory action-overlay visualizer (640x384 / 320x192) for all 5 unjev/sm primitives."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from unjev.env.themes import load_font
from unjev.sm_env.schema import SmAction, SmValidAction


def _coerce_action(a: SmAction | dict) -> SmAction:
    if isinstance(a, SmAction):
        return a
    if hasattr(a, "to_dict"):
        return SmAction.from_dict(a.to_dict())
    return SmAction.from_dict(a)


def _coerce_valid(v: SmValidAction | dict) -> SmValidAction:
    return v if isinstance(v, SmValidAction) else SmValidAction.from_dict(v)


def render_sm_action_overlay(
    image: Image.Image,
    instruction: str,
    pred_action: SmAction | dict,
    valid_actions: Sequence[SmValidAction | dict] | None = None,
    extra_particles: Sequence[SmAction | dict] | None = None,
    output_size: tuple[int, int] | None = None,
    title: str | None = None,
) -> Image.Image:
    """Render crisp 16:10 visual overlay showing CLICK/TYPE/SCROLL/KEY/DONE + particle cloud + valid bboxes."""
    pred = _coerce_action(pred_action)
    valids = [_coerce_valid(v) for v in valid_actions] if valid_actions else []
    particles = [_coerce_action(p) for p in extra_particles] if extra_particles else []

    base = image.convert("RGBA")
    W, H = base.size
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    # 1. Valid target bboxes / point markers (emerald)
    for va in valids:
        if va.type == "click":
            if va.has_bbox():
                bx0, by0, bx1, by1 = int(va.bbox[0] * W), int(va.bbox[1] * H), int(va.bbox[2] * W), int(va.bbox[3] * H)
                draw.rectangle([bx0, by0, bx1, by1], fill=(34, 197, 94, 48), outline=(22, 224, 98, 235), width=max(2, W // 260))
            elif va.point is not None:
                px, py = int(va.point[0] * W), int(va.point[1] * H)
                rr = max(10, H // 22)
                draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(34, 197, 94, 40), outline=(22, 224, 98, 235), width=2)

    # 2. Extra ParticleGAN click cloud (K=16)
    if particles:
        pr = max(3, H // 85)
        for pt in particles:
            if pt.type == "click":
                px, py = int(pt.x * W), int(pt.y * H)
                hit = any(v.matches(pt) for v in valids) if valids else True
                col = (56, 236, 255, 195) if hit else (251, 146, 60, 185)
                draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=col, outline=(12, 18, 28, 220), width=1)

    # 3. Primary predicted action visual indicator
    is_match: bool | None = any(v.matches(pred) for v in valids) if valids else None
    bot_h = max(22, H // 14)

    if pred.type == "click":
        px, py = int(pred.x * W), int(pred.y * H)
        ring_r = max(9, H // 32)
        arm = max(14, H // 20)
        mcol = (24, 240, 120, 255) if is_match is True else (255, 42, 92, 255)
        draw.ellipse([px - ring_r - 1, py - ring_r - 1, px + ring_r + 1, py + ring_r + 1], outline=(0, 0, 0, 220), width=4)
        draw.ellipse([px - ring_r, py - ring_r, px + ring_r, py + ring_r], outline=mcol, width=2)
        draw.line([(px - arm, py), (px + arm, py)], fill=(0, 0, 0, 220), width=4)
        draw.line([(px, py - arm), (px, py + arm)], fill=(0, 0, 0, 220), width=4)
        draw.line([(px - arm, py), (px + arm, py)], fill=mcol, width=2)
        draw.line([(px, py - arm), (px, py + arm)], fill=mcol, width=2)
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(255, 255, 255, 255))

    elif pred.type == "scroll":
        cx, cy = W // 2, H // 2
        arrow_h = max(38, H // 6)
        col = (34, 197, 94, 235) if is_match is True else (168, 85, 247, 235)
        draw.rounded_rectangle([cx - 72, cy - arrow_h, cx + 72, cy + arrow_h], radius=12, fill=(14, 20, 36, 210), outline=col, width=3)
        if pred.scroll_dy >= 0:  # scroll DOWN
            draw.line([(cx, cy - arrow_h + 14), (cx, cy + arrow_h - 18)], fill=col, width=6)
            draw.polygon([(cx - 18, cy + arrow_h - 26), (cx + 18, cy + arrow_h - 26), (cx, cy + arrow_h - 8)], fill=col)
        else:  # scroll UP
            draw.line([(cx, cy + arrow_h - 14), (cx, cy - arrow_h + 18)], fill=col, width=6)
            draw.polygon([(cx - 18, cy - arrow_h + 26), (cx + 18, cy - arrow_h + 26), (cx, cy - arrow_h + 8)], fill=col)

    else:
        # TYPE / KEY / DONE sleek bottom-docked badge
        badge_h = max(28, H // 11)
        if pred.type == "type":
            shown = pred.text if pred.text else f"span[{pred.span_start}:{pred.span_end}]"
            if len(shown) > 26:
                shown = shown[:23] + "..."
            label = f'TYPE "{shown}"'
            bcol = (22, 163, 74, 235) if is_match is True else (234, 88, 12, 235)
        elif pred.type == "key":
            label = f"KEY: {pred.key.upper()}"
            bcol = (22, 163, 74, 235) if is_match is True else (37, 99, 235, 235)
        elif pred.type == "wait":
            label = "WAIT"
            bcol = (245, 158, 11, 235) if is_match is not False else (225, 29, 72, 235)
        else:
            label = "DONE"
            bcol = (16, 185, 129, 235) if is_match is not False else (225, 29, 72, 235)
        bfnt = load_font("LiberationMono", max(13, int(badge_h * 0.48)), bold=True)
        tw = int(draw.textlength(label, font=bfnt))
        bw = min(W - 24, max(120, tw + 28))
        bx0 = (W - bw) // 2
        by0 = H - bot_h - badge_h - 8
        draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + badge_h], radius=8, fill=bcol, outline=(255, 255, 255, 235), width=2)
        draw.text((W // 2, by0 + badge_h // 2), label, font=bfnt, fill=(255, 255, 255, 255), anchor="mm")

    # 4. Top instruction bar
    top_text = title if title else instruction
    if top_text:
        strip_h = max(22, H // 15)
        draw.rectangle([0, 0, W, strip_h], fill=(10, 14, 24, 210))
        tfnt = load_font("OpenSans", max(11, int(strip_h * 0.56)), bold=False)
        max_chars = max(36, W // 8)
        shown = top_text if len(top_text) <= max_chars else top_text[: max_chars - 3] + "..."
        draw.text((8, strip_h // 2), shown, font=tfnt, fill=(240, 246, 255, 255), anchor="lm")

    # 5. Bottom action telemetry strip
    draw.rectangle([0, H - bot_h, W, H], fill=(10, 14, 24, 220))
    afnt = load_font("LiberationMono", max(11, int(bot_h * 0.52)), bold=True)
    draw.text((8, H - bot_h // 2), pred.canonical_str(), font=afnt, fill=(255, 255, 255, 255), anchor="lm")

    if is_match is not None:
        tag = "HIT" if is_match else "MISS"
        tcol = (34, 197, 94, 255) if is_match else (244, 63, 94, 255)
        pill_w = max(44, W // 11)
        draw.rounded_rectangle([W - pill_w - 6, H - bot_h + 3, W - 6, H - 3], radius=4, fill=tcol)
        draw.text((W - pill_w // 2 - 6, H - bot_h // 2), tag, font=afnt, fill=(255, 255, 255, 255), anchor="mm")

    out = Image.alpha_composite(base, ov).convert("RGB")
    if output_size is not None and out.size != tuple(output_size):
        out = out.resize(tuple(output_size), resample=Image.Resampling.LANCZOS)
    return out


def pil_to_sm_hypergan_tensor(img: Image.Image) -> np.ndarray:
    """Convert RGB PIL.Image -> float32 CHW numpy array in [-1, 1]."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return np.transpose(arr, (2, 0, 1))
