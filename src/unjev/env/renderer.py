"""2x-supersampled Pillow renderer (384x384) and HyperGAN-ready action-overlay visualizer for MineOS."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from unjev.env.schema import (
    Action,
    BBox,
    DEFAULT_IMAGE_SIZE,
    UIState,
    ValidAction,
    Widget,
)
from unjev.env.themes import THEMES, ThemePalette, load_font


def _px_rect(bbox: BBox, scale: int) -> tuple[int, int, int, int]:
    return (
        int(round(bbox[0] * scale)),
        int(round(bbox[1] * scale)),
        int(round(bbox[2] * scale)),
        int(round(bbox[3] * scale)),
    )


def _draw_bevel_box(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    light: tuple[int, int, int],
    dark: tuple[int, int, int],
    thickness: int = 3,
    sunken: bool = False,
) -> None:
    x0, y0, x1, y1 = rect
    draw.rectangle(rect, fill=fill)
    tl = dark if sunken else light
    br = light if sunken else dark
    for i in range(thickness):
        draw.line([(x0 + i, y0 + i), (x1 - i, y0 + i)], fill=tl, width=1)
        draw.line([(x0 + i, y0 + i), (x0 + i, y1 - i)], fill=tl, width=1)
        draw.line([(x0 + i, y1 - i), (x1 - i, y1 - i)], fill=br, width=1)
        draw.line([(x1 - i, y0 + i), (x1 - i, y1 - i)], fill=br, width=1)


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    text: str,
    font,
    fill: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = rect
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    draw.text((cx, cy), text, font=font, fill=fill, anchor="mm")


def _draw_flag(draw: ImageDraw.ImageDraw, rect: tuple[int, int, int, int], pal: ThemePalette) -> None:
    x0, y0, x1, y1 = rect
    w = x1 - x0
    h = y1 - y0
    cx = x0 + int(w * 0.52)
    top_y = y0 + int(h * 0.20)
    bot_y = y0 + int(h * 0.78)
    pole_w = max(2, int(w * 0.07))

    # Base pedestal
    base_y0 = bot_y - max(2, int(h * 0.06))
    draw.rectangle(
        [x0 + int(w * 0.28), base_y0, x0 + int(w * 0.76), bot_y + max(2, int(h * 0.05))],
        fill=pal.ms_flag_pole,
    )
    # Pole
    draw.rectangle([cx - pole_w // 2, top_y, cx + pole_w // 2 + 1, bot_y], fill=pal.ms_flag_pole)
    # Vivid red triangular pennant pointing left
    tri = [
        (cx, top_y),
        (x0 + int(w * 0.22), top_y + int(h * 0.19)),
        (cx, top_y + int(h * 0.37)),
    ]
    draw.polygon(tri, fill=pal.ms_flag_cloth)


def _draw_mine(draw: ImageDraw.ImageDraw, rect: tuple[int, int, int, int], pal: ThemePalette) -> None:
    x0, y0, x1, y1 = rect
    w = x1 - x0
    h = y1 - y0
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    rad = int(min(w, h) * 0.25)
    spike = int(min(w, h) * 0.38)
    sw = max(2, int(min(w, h) * 0.07))

    # 8 spikes
    for ang_deg in range(0, 180, 45):
        ang = math.radians(ang_deg)
        dx = int(round(math.cos(ang) * spike))
        dy = int(round(math.sin(ang) * spike))
        draw.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=pal.ms_mine_fill, width=sw)
    draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=pal.ms_mine_fill)
    # Tiny white specular glint
    glint_r = max(2, rad // 3)
    draw.ellipse(
        [cx - rad // 2 - glint_r // 2, cy - rad // 2 - glint_r // 2, cx - rad // 2 + glint_r, cy - rad // 2 + glint_r],
        fill=(255, 255, 255),
    )


def _draw_widget(
    draw: ImageDraw.ImageDraw,
    w: Widget,
    scale: int,
    pal: ThemePalette,
    font_name: str,
) -> None:
    rect = _px_rect(w.bbox, scale)
    x0, y0, x1, y1 = rect
    h = y1 - y0

    if w.kind == "close_btn":
        bg = pal.close_bg
        fg = pal.close_fg
        _draw_bevel_box(draw, rect, fill=bg, light=pal.bevel_light, dark=pal.bevel_dark, thickness=max(2, scale // 256))
        fnt = load_font(font_name, max(18, int(h * 0.62)), bold=True)
        _draw_centered_text(draw, rect, "X", fnt, fg)
        return

    if w.kind == "button":
        if w.style == "primary":
            bg, fg = pal.btn_primary_bg, pal.btn_primary_fg
        elif w.style == "danger":
            bg, fg = pal.btn_danger_bg, pal.btn_danger_fg
        else:
            bg, fg = pal.btn_secondary_bg, pal.btn_secondary_fg

        radius = max(4, scale // 96) if pal.name != "win95_classic" else 0
        if radius > 0:
            draw.rounded_rectangle(rect, radius=radius, fill=bg, outline=pal.btn_border, width=max(2, scale // 256))
        else:
            _draw_bevel_box(draw, rect, fill=bg, light=pal.bevel_light, dark=pal.bevel_dark, thickness=max(3, scale // 220))
            draw.rectangle(rect, outline=pal.btn_border, width=max(2, scale // 384))
        fnt = load_font(font_name, max(20, int(h * 0.44)), bold=True)
        _draw_centered_text(draw, rect, w.label, fnt, fg)
        return

    if w.kind == "text_input":
        # Label cleanly above the input box & focus glow
        lbl_font = load_font(font_name, max(20, int(h * 0.36)), bold=True)
        draw.text((x0 + 2, y0 - int(h * 0.56)), f"{w.label}:", font=lbl_font, fill=pal.text_primary)

        # Crisp focus glow + border when focused
        if w.focused:
            glow_pad = max(5, scale // 140)
            draw.rounded_rectangle(
                [x0 - glow_pad, y0 - glow_pad, x1 + glow_pad, y1 + glow_pad],
                radius=max(6, scale // 90),
                fill=pal.input_focus_glow,
            )
            border_color = pal.input_focus_border
            border_w = max(5, scale // 140)
        else:
            border_color = pal.input_border
            border_w = max(2, scale // 256)

        draw.rounded_rectangle(
            rect,
            radius=max(4, scale // 128) if pal.name != "win95_classic" else 0,
            fill=pal.input_bg,
            outline=border_color,
            width=border_w,
        )

        # Render typed text + vertical caret when focused
        txt_font = load_font("LiberationMono", max(24, int(h * 0.50)), bold=False)
        tx = x0 + max(14, scale // 52)
        ty = (y0 + y1) // 2
        if w.text:
            draw.text((tx, ty), w.text, font=txt_font, fill=pal.input_text, anchor="lm")
            bbox_t = draw.textbbox((tx, ty), w.text, font=txt_font, anchor="lm")
            caret_x = bbox_t[2] + max(4, scale // 190)
        else:
            caret_x = tx + 2

        if w.focused:
            caret_pad = int(h * 0.20)
            caret_w = max(4, scale // 190)
            draw.rectangle([caret_x, y0 + caret_pad, caret_x + caret_w, y1 - caret_pad], fill=pal.caret_color)
        return

    if w.kind == "checkbox":
        # Subtle clickable row pill so valid bbox is visually crisp
        row_radius = max(4, scale // 120)
        draw.rounded_rectangle(
            rect,
            radius=row_radius,
            fill=pal.banner_bg,
            outline=pal.banner_border,
            width=max(2, scale // 384),
        )
        box_s = int(h * 0.56)
        bx0 = x0 + int(h * 0.24)
        by0 = (y0 + y1 - box_s) // 2
        bx1 = bx0 + box_s
        by1 = by0 + box_s
        draw.rectangle(
            [bx0, by0, bx1, by1],
            fill=pal.checkbox_bg,
            outline=pal.checkbox_border,
            width=max(3, scale // 240),
        )
        if w.checked:
            cw = max(5, box_s // 6)
            p1 = (bx0 + int(box_s * 0.18), by0 + int(box_s * 0.52))
            p2 = (bx0 + int(box_s * 0.43), by0 + int(box_s * 0.78))
            p3 = (bx0 + int(box_s * 0.84), by0 + int(box_s * 0.22))
            draw.line([p1, p2, p3], fill=pal.checkbox_check, width=cw, joint="curve")

        lbl_font = load_font(font_name, max(22, int(h * 0.44)), bold=True)
        draw.text((bx1 + int(h * 0.28), (y0 + y1) // 2), w.label, font=lbl_font, fill=pal.text_primary, anchor="lm")


def render_state(state: UIState, size: int = DEFAULT_IMAGE_SIZE, supersample: int = 2) -> Image.Image:
    """Render a MineOS UIState into a crisp RGB PIL.Image of shape (size, size)."""
    pal = THEMES.get(state.theme, THEMES["light_modern"])
    S = size * supersample

    img = Image.new("RGB", (S, S), pal.desktop_bg)
    draw = ImageDraw.Draw(img)

    # Subtle desktop wallpaper grid lines
    grid_step = max(24, S // 16)
    for gx in range(0, S, grid_step):
        draw.line([(gx, 0), (gx, S)], fill=pal.desktop_grid, width=max(1, supersample))
    for gy in range(0, S, grid_step):
        draw.line([(0, gy), (S, gy)], fill=pal.desktop_grid, width=max(1, supersample))

    # Window shadow + outer window frame
    win_rect = _px_rect(state.window_bbox, S)
    wx0, wy0, wx1, wy1 = win_rect
    sh = max(6, S // 96)
    draw.rectangle([wx0 + sh, wy0 + sh, wx1 + sh, wy1 + sh], fill=pal.window_shadow)
    _draw_bevel_box(
        draw,
        win_rect,
        fill=pal.window_bg,
        light=pal.bevel_light,
        dark=pal.bevel_dark,
        thickness=max(4, S // 192),
    )
    draw.rectangle(win_rect, outline=pal.window_border, width=max(2, S // 384))

    # Title bar
    title_h = int(round(0.092 * S))
    inset = max(4, S // 192)
    title_rect = (wx0 + inset, wy0 + inset, wx1 - inset, wy0 + title_h)
    draw.rectangle(title_rect, fill=pal.title_bg)
    title_font = load_font(state.font, max(22, int(title_h * 0.46)), bold=True)
    if state.layout_variant == "flipped_hud":
        # Close button on left -> right-align title text
        draw.text(
            (title_rect[2] - int(title_h * 0.35), (title_rect[1] + title_rect[3]) // 2),
            state.window_title,
            font=title_font,
            fill=pal.title_text,
            anchor="rm",
        )
    else:
        draw.text(
            (title_rect[0] + int(title_h * 0.30), (title_rect[1] + title_rect[3]) // 2),
            state.window_title,
            font=title_font,
            fill=pal.title_text,
            anchor="lm",
        )

    # Top prompt / HUD banner inside window
    if state.prompt_banner:
        pad_x = int(round(0.032 * S))
        ban_y0 = wy0 + title_h + int(round(0.012 * S))
        ban_h = int(round(0.072 * S))
        ban_rect = (wx0 + pad_x, ban_y0, wx1 - pad_x, ban_y0 + ban_h)
        draw.rectangle(ban_rect, fill=pal.banner_bg, outline=pal.banner_border, width=max(2, S // 384))
        ban_font = load_font(state.font, max(20, int(ban_h * 0.44)), bold=True)
        _draw_centered_text(draw, ban_rect, state.prompt_banner, ban_font, pal.banner_text)

    # Minesweeper Board (if present)
    if state.board is not None:
        board = state.board
        brect = _px_rect(board.board_bbox, S)
        frame_pad = max(6, S // 128)
        _draw_bevel_box(
            draw,
            (brect[0] - frame_pad, brect[1] - frame_pad, brect[2] + frame_pad, brect[3] + frame_pad),
            fill=pal.ms_frame_bg,
            light=pal.bevel_light,
            dark=pal.bevel_dark,
            thickness=max(4, S // 192),
            sunken=True,
        )
        for r in range(board.rows):
            for c in range(board.cols):
                crect = _px_rect(board.cell_bbox(r, c), S)
                cell_h = crect[3] - crect[1]
                is_exp = board.exploded_cell == (r, c)
                if board.revealed[r][c]:
                    fill = pal.ms_mine_boom_bg if is_exp else pal.ms_revealed_bg
                    draw.rectangle(crect, fill=fill, outline=pal.ms_revealed_border, width=max(2, S // 384))
                    if board.mines[r][c]:
                        _draw_mine(draw, crect, pal)
                    else:
                        clue = board.clues[r][c]
                        if clue > 0:
                            cfont = load_font(state.font, max(28, int(cell_h * 0.62)), bold=True)
                            ccol = pal.ms_clue_colors.get(clue, pal.text_primary)
                            _draw_centered_text(draw, crect, str(clue), cfont, ccol)
                else:
                    # Raised 3D unrevealed tile
                    _draw_bevel_box(
                        draw,
                        crect,
                        fill=pal.ms_hidden_bg,
                        light=pal.ms_hidden_light,
                        dark=pal.ms_hidden_dark,
                        thickness=max(4, int(cell_h * 0.085)),
                    )
                    draw.rectangle(crect, outline=pal.window_border, width=max(1, S // 512))
                    if board.flagged[r][c]:
                        _draw_flag(draw, crect, pal)

    # Interactive widgets (close button, inputs, checkboxes, action buttons)
    for w in state.widgets:
        _draw_widget(draw, w, S, pal, state.font)

    # Bottom Status Banner (makes DONE() / Victory / Defused / Boom unmistakable from pixels!)
    if state.status_banner:
        pad_x = int(round(0.032 * S))
        st_h = int(round(0.070 * S))
        st_y1 = wy1 - int(round(0.014 * S))
        st_y0 = st_y1 - st_h
        st_rect = (wx0 + pad_x, st_y0, wx1 - pad_x, st_y1)
        if state.status_kind == "success":
            sbg, sfg = pal.success_bg, pal.success_fg
        elif state.status_kind == "error":
            sbg, sfg = pal.error_bg, pal.error_fg
        else:
            sbg, sfg = pal.banner_bg, pal.banner_text
        draw.rounded_rectangle(st_rect, radius=max(6, S // 128), fill=sbg)
        st_font = load_font(state.font, max(24, int(st_h * 0.56)), bold=True)
        _draw_centered_text(draw, st_rect, state.status_banner, st_font, sfg)

    if supersample > 1:
        img = img.resize((size, size), resample=Image.Resampling.LANCZOS)
    return img


# ---------------------------------------------------------------------------
# HyperGAN-Ready Action Overlay Visualizer & Rollout Filmstrips
# ---------------------------------------------------------------------------
def _coerce_action(a: Action | dict) -> Action:
    return a if isinstance(a, Action) else Action.from_dict(a)


def _coerce_valid(v: ValidAction | dict) -> ValidAction:
    return v if isinstance(v, ValidAction) else ValidAction.from_dict(v)


def render_action_overlay(
    image: Image.Image,
    instruction: str,
    pred_action: Action | dict,
    valid_actions: Sequence[ValidAction | dict] | None = None,
    extra_particles: Sequence[Action | dict] | None = None,
    output_size: int | None = None,
    title: str | None = None,
) -> Image.Image:
    """Render crisp visual overlay of predicted action, particle cloud, and valid target bboxes.

    Designed for direct use inside HyperGAN's live Observatory [sampling] viewer AND offline/rollout filmstrips.
    Returns an RGB PIL.Image of shape (output_size, output_size) (or image.size if output_size is None).
    """
    pred = _coerce_action(pred_action)
    valids = [_coerce_valid(v) for v in valid_actions] if valid_actions else []
    particles = [_coerce_action(p) for p in extra_particles] if extra_particles else []

    base = image.convert("RGBA")
    W, H = base.size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 1. Valid target bboxes (emerald translucent fill + crisp outline)
    for va in valids:
        if va.type == "click" and va.bbox[2] > va.bbox[0] and va.bbox[3] > va.bbox[1]:
            bx0 = int(round(va.bbox[0] * W))
            by0 = int(round(va.bbox[1] * H))
            bx1 = int(round(va.bbox[2] * W))
            by1 = int(round(va.bbox[3] * H))
            draw.rectangle([bx0, by0, bx1, by1], fill=(34, 197, 94, 48), outline=(22, 224, 98, 235), width=max(2, W // 150))

    # 2. ParticleGAN extra particles cloud (K samples from G(screenshot, z_1..z_K))
    if particles:
        pr = max(3, W // 85)
        for pt in particles:
            if pt.type == "click":
                px = int(round(pt.x * W))
                py = int(round(pt.y * H))
                hit = any(v.matches(pt) for v in valids) if valids else True
                col = (56, 236, 255, 195) if hit else (251, 146, 60, 185)
                draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=col, outline=(12, 18, 28, 220), width=1)

    # 3. Primary predicted action visual marker
    is_match: bool | None = any(v.matches(pred) for v in valids) if valids else None
    if pred.type == "click":
        px = int(round(pred.x * W))
        py = int(round(pred.y * H))
        ring_r = max(9, W // 34)
        arm = max(14, W // 22)
        main_col = (24, 240, 120, 255) if is_match is True else (255, 42, 92, 255)
        # High-contrast dark halo + bright crosshair
        draw.ellipse([px - ring_r - 1, py - ring_r - 1, px + ring_r + 1, py + ring_r + 1], outline=(0, 0, 0, 220), width=4)
        draw.ellipse([px - ring_r, py - ring_r, px + ring_r, py + ring_r], outline=main_col, width=2)
        draw.line([(px - arm, py), (px + arm, py)], fill=(0, 0, 0, 220), width=4)
        draw.line([(px, py - arm), (px, py + arm)], fill=(0, 0, 0, 220), width=4)
        draw.line([(px - arm, py), (px + arm, py)], fill=main_col, width=2)
        draw.line([(px, py - arm), (px, py + arm)], fill=main_col, width=2)
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(255, 255, 255, 255))
    elif pred.type == "type":
        badge_w = int(W * 0.60)
        badge_h = max(30, H // 11)
        bot_h_est = max(24, H // 15)
        bx0 = (W - badge_w) // 2
        by0 = H - bot_h_est - badge_h - 10
        badge_col = (22, 163, 74, 232) if is_match is True else (234, 88, 12, 232)
        draw.rounded_rectangle([bx0, by0, bx0 + badge_w, by0 + badge_h], radius=8, fill=badge_col, outline=(255, 255, 255, 235), width=2)
        bfnt = load_font("LiberationMono", max(13, badge_h // 2), bold=True)
        draw.text((W // 2, by0 + badge_h // 2), f'TYPE "{pred.text}"', font=bfnt, fill=(255, 255, 255, 255), anchor="mm")
    else:
        badge_w = int(W * 0.38)
        badge_h = max(30, H // 11)
        bot_h_est = max(24, H // 15)
        bx0 = (W - badge_w) // 2
        by0 = H - bot_h_est - badge_h - 10
        badge_col = (16, 185, 129, 235) if is_match is not False else (225, 29, 72, 235)
        draw.rounded_rectangle([bx0, by0, bx0 + badge_w, by0 + badge_h], radius=8, fill=badge_col, outline=(255, 255, 255, 235), width=2)
        bfnt = load_font("OpenSans", max(14, badge_h // 2), bold=True)
        draw.text((W // 2, by0 + badge_h // 2), "DONE", font=bfnt, fill=(255, 255, 255, 255), anchor="mm")

    # 4. Sleek translucent top instruction strip (only if instruction/title provided)
    top_text = title if title else instruction
    if top_text:
        strip_h = max(22, H // 16)
        draw.rectangle([0, 0, W, strip_h], fill=(10, 14, 24, 205))
        tfnt = load_font("OpenSans", max(11, int(strip_h * 0.56)), bold=False)
        shown = top_text if len(top_text) <= 52 else top_text[:49] + "..."
        draw.text((8, strip_h // 2), shown, font=tfnt, fill=(240, 246, 255, 255), anchor="lm")

    # 5. Sleek translucent bottom action HUD strip
    bot_h = max(24, H // 15)
    draw.rectangle([0, H - bot_h, W, H], fill=(10, 14, 24, 215))
    afnt = load_font("LiberationMono", max(11, int(bot_h * 0.54)), bold=True)
    draw.text((8, H - bot_h // 2), pred.canonical_str(), font=afnt, fill=(255, 255, 255, 255), anchor="lm")

    if is_match is not None:
        tag = "HIT" if is_match else "MISS"
        tcol = (34, 197, 94, 255) if is_match else (244, 63, 94, 255)
        pill_w = max(44, W // 7)
        draw.rounded_rectangle([W - pill_w - 6, H - bot_h + 3, W - 6, H - 3], radius=4, fill=tcol)
        draw.text((W - pill_w // 2 - 6, H - bot_h // 2), tag, font=afnt, fill=(255, 255, 255, 255), anchor="mm")

    out = Image.alpha_composite(base, overlay).convert("RGB")
    if output_size is not None and out.size != (output_size, output_size):
        out = out.resize((output_size, output_size), resample=Image.Resampling.LANCZOS)
    return out


def pil_to_hypergan_tensor(img: Image.Image) -> np.ndarray:
    """Convert RGB PIL.Image -> float32 CHW numpy array in [-1, 1] (HyperGAN preview contract)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return np.transpose(arr, (2, 0, 1))


def make_contact_sheet(
    images: Sequence[Image.Image],
    cols: int = 4,
    pad: int = 8,
    bg: tuple[int, int, int] = (18, 22, 30),
) -> Image.Image:
    """Arrange equal-sized PIL images into a clean contact sheet grid."""
    if not images:
        return Image.new("RGB", (256, 256), bg)
    w, h = images[0].size
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), bg)
    for idx, im in enumerate(images):
        r = idx // cols
        c = idx % cols
        if im.size != (w, h):
            im = im.resize((w, h), resample=Image.Resampling.LANCZOS)
        sheet.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    return sheet
