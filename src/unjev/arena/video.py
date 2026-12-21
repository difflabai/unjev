"""Studio-quality 1280x720 yuv420p +faststart H.264 MP4 renderer for the unjev Generalization Arena."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unjev.arena.types import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    ArenaAction,
    ArenaEpisodeResult,
    ArenaStepRecord,
    VideoRenderConfig,
)

_FONT_BOLD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
_FONT_REG_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_FONT_MONO_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Bold.ttf",
    "/usr/share/fonts/liberation-mono/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
)

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _load_font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (kind, int(size))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    cands = (
        _FONT_BOLD_CANDIDATES
        if kind == "bold"
        else (_FONT_MONO_CANDIDATES if kind == "mono" else _FONT_REG_CANDIDATES)
    )
    for path in cands:
        if Path(path).is_file():
            try:
                f = ImageFont.truetype(path, int(size))
                _FONT_CACHE[key] = f
                return f
            except Exception:
                pass
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _safe_ascii(text: str, max_len: int = 120, *, preserve_spaces: bool = False) -> str:
    s = str(text or "").replace("\u2014", "-").replace("\u2013", "-").replace("\u00b7", "|").replace("\u00d7", "x")
    clean = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in s)
    if not preserve_spaces:
        clean = " ".join(clean.split())
    if len(clean) > max_len:
        return clean[: max_len - 3] + "..."
    return clean


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    fill: tuple[int, int, int],
    text_fill: tuple[int, int, int] = (255, 255, 255),
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    pad_x: int = 12,
    pad_y: int = 5,
    radius: int = 8,
) -> int:
    x, y = xy
    box = draw.textbbox((0, 0), text, font=font)
    tw = box[2] - box[0]
    th = box[3] - box[1]
    w = tw + 2 * pad_x
    h = th + 2 * pad_y
    draw.rounded_rectangle([x, y, x + w, y + h], radius=radius, fill=fill)
    draw.text((x + pad_x, y + pad_y - box[1]), text, font=font, fill=text_fill)
    return w


def _compose_title_card(
    suite: str,
    title: str,
    subtitle: str,
    prompt: str,
    *,
    width: int = 1280,
    height: int = 720,
) -> Image.Image:
    im = Image.new("RGB", (width, height), (11, 17, 32))
    dr = ImageDraw.Draw(im)
    # Subtle header accent bar
    dr.rectangle([0, 0, width, 8], fill=(56, 189, 248))
    dr.rounded_rectangle([88, 120, width - 88, height - 120], radius=22, fill=(18, 28, 48), outline=(51, 65, 85), width=2)

    f_pill = _load_font("bold", 18)
    f_title = _load_font("bold", 44)
    f_sub = _load_font("reg", 24)
    f_lbl = _load_font("bold", 16)
    f_prompt = _load_font("mono", 20)

    _draw_pill(dr, (132, 160), _safe_ascii(f"UNJEV GENERALIZATION ARENA | {suite.upper()}", 60), fill=(37, 99, 235), font=f_pill)
    dr.text((132, 224), _safe_ascii(title, 52), font=f_title, fill=(248, 250, 252))
    if subtitle:
        dr.text((132, 288), _safe_ascii(subtitle, 84), font=f_sub, fill=(148, 163, 184))

    dr.line([(132, 354), (width - 132, 354)], fill=(51, 65, 85), width=2)
    dr.text((132, 380), "ZERO-SHOT PROMPT GIVEN TO AGENT", font=f_lbl, fill=(56, 189, 248))
    # Wrap prompt across up to 3 lines cleanly
    words = _safe_ascii(prompt, 240).split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = (cur + " " + w).strip()
        if len(cand) <= 68:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    py = 416
    for ln in lines[:4]:
        dr.text((132, py), ln, font=f_prompt, fill=(226, 232, 240))
        py += 34
    return im


def _compose_summary_card(
    title: str,
    outcome_text: str,
    success: bool,
    metric_lines: Sequence[str],
    *,
    subtitle: str = "",
    width: int = 1280,
    height: int = 720,
) -> Image.Image:
    im = Image.new("RGB", (width, height), (11, 17, 32))
    dr = ImageDraw.Draw(im)
    accent = (22, 163, 74) if success else (234, 88, 12)
    dr.rectangle([0, 0, width, 8], fill=accent)
    dr.rounded_rectangle([88, 92, width - 88, height - 92], radius=22, fill=(18, 28, 48), outline=(51, 65, 85), width=2)

    f_pill = _load_font("bold", 20)
    f_title = _load_font("bold", 38)
    f_sub = _load_font("reg", 20)
    f_row = _load_font("mono", 22)

    _draw_pill(dr, (132, 130), _safe_ascii(outcome_text, 44), fill=accent, font=f_pill)
    dr.text((132, 188), _safe_ascii(title, 56), font=f_title, fill=(248, 250, 252))
    if subtitle:
        dr.text((132, 240), _safe_ascii(subtitle, 90), font=f_sub, fill=(148, 163, 184))
    dr.line([(132, 282), (width - 132, 282)], fill=(51, 65, 85), width=2)

    y = 310
    for ln in metric_lines[:9]:
        dr.text((132, y), _safe_ascii(ln, 78, preserve_spaces=True), font=f_row, fill=(226, 232, 240))
        y += 34
    return im


def _draw_action_overlay(
    im: Image.Image,
    action: ArenaAction,
    *,
    vp_x: int,
    vp_y: int,
    vp_w: int,
    vp_h: int,
    legal: bool,
    hit: bool,
    show_particles: bool,
) -> None:
    dr = ImageDraw.Draw(im)

    if show_particles and action.particle_xy:
        ptypes = action.particle_types
        for idx, (px, py) in enumerate(action.particle_xy):
            if ptypes and idx < len(ptypes) and ptypes[idx] != "click":
                continue
            cx = int(round(vp_x + float(np.clip(px, 0.0, 1.0)) * vp_w))
            cy = int(round(vp_y + float(np.clip(py, 0.0, 1.0)) * vp_h))
            col = (250, 204, 21) if idx == action.selected_particle else (56, 189, 248)
            r = 5 if idx == action.selected_particle else 4
            dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(11, 17, 32), width=1)

    if action.type == "click":
        cx = int(round(vp_x + action.x * vp_w))
        cy = int(round(vp_y + action.y * vp_h))
        col = (34, 197, 94) if hit else ((245, 158, 11) if legal else (239, 68, 68))
        # High-contrast dark shadow + crisp reticle ring + crosshairs
        dr.ellipse([cx - 17, cy - 17, cx + 17, cy + 17], outline=(11, 17, 32), width=5)
        dr.ellipse([cx - 17, cy - 17, cx + 17, cy + 17], outline=col, width=3)
        dr.line([(cx - 24, cy), (cx - 9, cy)], fill=col, width=3)
        dr.line([(cx + 9, cy), (cx + 24, cy)], fill=col, width=3)
        dr.line([(cx, cy - 24), (cx, cy - 9)], fill=col, width=3)
        dr.line([(cx, cy + 9), (cx, cy + 24)], fill=col, width=3)
        dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=col)

    elif action.type == "scroll":
        cx = vp_x + vp_w - 46
        cy = vp_y + vp_h // 2
        down = action.scroll_dy >= 0.0
        col = (56, 189, 248)
        dr.rounded_rectangle([cx - 22, cy - 38, cx + 22, cy + 38], radius=10, fill=(15, 23, 42), outline=col, width=2)
        if down:
            dr.line([(cx, cy - 22), (cx, cy + 16)], fill=col, width=4)
            dr.polygon([(cx - 11, cy + 8), (cx + 11, cy + 8), (cx, cy + 24)], fill=col)
        else:
            dr.line([(cx, cy + 22), (cx, cy - 16)], fill=col, width=4)
            dr.polygon([(cx - 11, cy - 8), (cx + 11, cy - 8), (cx, cy - 24)], fill=col)


def compose_step_frame(
    frame_rgb: np.ndarray,
    *,
    suite: str,
    step_idx: int,
    total_steps: int,
    action: ArenaAction | None,
    instruction: str,
    legal: bool = True,
    hit: bool = False,
    badge: str = "",
    hud_stats: dict[str, Any] | None = None,
    config: VideoRenderConfig | None = None,
    episode_label: str = "",
) -> Image.Image:
    """Compose a single crisp 1280x720 frame with top/bottom HUD and optional action/particle overlay."""
    cfg = config or VideoRenderConfig()
    W, H = int(cfg.width), int(cfg.height)
    im = Image.new("RGB", (W, H), (11, 17, 32))
    dr = ImageDraw.Draw(im)

    # Top bar (0..58)
    dr.rectangle([0, 0, W, 58], fill=(15, 23, 42))
    dr.line([(0, 58), (W, 58)], fill=(30, 41, 59), width=2)

    f_pill = _load_font("bold", 16)
    f_hdr = _load_font("bold", 17)
    f_stat = _load_font("mono", 15)
    f_act = _load_font("mono", 18)
    f_inst = _load_font("reg", 15)

    x_cur = 18
    w_p = _draw_pill(dr, (x_cur, 14), suite.upper(), fill=(37, 99, 235), font=f_pill)
    x_cur += w_p + 12
    mod_raw = cfg.model_label or "unjev"
    if episode_label:
        ep_s = _safe_ascii(episode_label, 30)
        mod_s = _safe_ascii(mod_raw, max(12, 56 - len(ep_s)))
        hdr_txt = f"{mod_s} | {ep_s}"
    else:
        hdr_txt = _safe_ascii(mod_raw, 56)
    dr.text((x_cur, 19), hdr_txt, font=f_hdr, fill=(241, 245, 249))

    # Right-aligned HUD stats
    if hud_stats:
        stat_str = "  |  ".join(f"{k}: {v}" for k, v in list(hud_stats.items())[:4])
        stat_str = _safe_ascii(stat_str, 68)
        sb = dr.textbbox((0, 0), stat_str, font=f_stat)
        sw = sb[2] - sb[0]
        _draw_pill(
            dr,
            (W - sw - 42, 15),
            stat_str,
            fill=(30, 41, 59),
            text_fill=(125, 211, 252),
            font=f_stat,
        )

    # Main 960x576 viewport (centered horizontally, exact 1:1 pixels on 1280x720!)
    src_im = Image.fromarray(frame_rgb, mode="RGB")
    vp_h = min(ARENA_HEIGHT, H - 140)
    vp_w = int(round(vp_h * (ARENA_WIDTH / float(ARENA_HEIGHT))))
    if src_im.size != (vp_w, vp_h):
        src_im = src_im.resize((vp_w, vp_h), resample=Image.Resampling.LANCZOS)
    vp_x = (W - vp_w) // 2
    vp_y = 62
    dr.rectangle([vp_x - 2, vp_y - 2, vp_x + vp_w + 1, vp_y + vp_h + 1], outline=(51, 65, 85), width=2)
    im.paste(src_im, (vp_x, vp_y))

    if action is not None:
        _draw_action_overlay(
            im,
            action,
            vp_x=vp_x,
            vp_y=vp_y,
            vp_w=vp_w,
            vp_h=vp_h,
            legal=legal,
            hit=hit,
            show_particles=bool(cfg.show_particles),
        )

    # Bottom bar (642..720)
    by = H - 76
    dr.rectangle([0, by, W, H], fill=(15, 23, 42))
    dr.line([(0, by), (W, by)], fill=(30, 41, 59), width=2)

    bx = 18
    step_txt = f"STEP {step_idx}/{total_steps}" if total_steps > 0 else f"STEP {step_idx}"
    bx += _draw_pill(dr, (bx, by + 10), step_txt, fill=(51, 65, 85), font=f_pill) + 12

    if action is not None:
        act_str = _safe_ascii(action.canonical_str(), 54)
        dr.text((bx, by + 13), act_str, font=f_act, fill=(248, 250, 252))
        ab = dr.textbbox((0, 0), act_str, font=f_act)
        bx += (ab[2] - ab[0]) + 16
        if badge:
            b_col = (22, 163, 74) if hit else ((217, 119, 6) if legal else (220, 38, 38))
            bx += _draw_pill(dr, (bx, by + 10), _safe_ascii(badge, 28), fill=b_col, font=f_pill) + 12
        if action.latency_ms > 0.0:
            lat_txt = f"{action.latency_ms:.0f}ms"
            dr.text((W - 96, by + 15), lat_txt, font=f_stat, fill=(148, 163, 184))
    else:
        _draw_pill(dr, (bx, by + 10), _safe_ascii(badge or "FINAL STATE", 28), fill=(37, 99, 235), font=f_pill)

    dr.text(
        (18, by + 47),
        f"Prompt: {_safe_ascii(instruction, 118)}",
        font=f_inst,
        fill=(148, 163, 184),
    )
    return im


class _FFmpegWriter:
    """Stream RGB24 PIL frames directly to ffmpeg -> 1280x720 yuv420p +faststart H.264 MP4."""

    def __init__(self, out_path: Path, *, width: int, height: int, fps: int) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> "_FFmpegWriter":
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.out_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def write_frame(self, img: Image.Image, repeat: int = 1) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        if img.size != (self.width, self.height):
            img = img.resize((self.width, self.height), resample=Image.Resampling.LANCZOS)
        raw = img.convert("RGB").tobytes()
        for _ in range(max(1, int(repeat))):
            self._proc.stdin.write(raw)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
        stderr = b""
        if self._proc.stderr is not None:
            stderr = self._proc.stderr.read()
        rc = self._proc.wait()
        if exc_type is None and rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}) for {self.out_path}: {stderr.decode('utf-8', 'replace')}")


def _format_episode_metric_lines(episode: ArenaEpisodeResult) -> list[str]:
    lines: list[str] = [
        f"Episode: {episode.episode_id}  |  Seed: {episode.seed}  |  Steps: {episode.num_steps}",
        f"Termination: {episode.termination_reason or 'complete'}",
    ]
    for k, v in episode.metrics.items():
        if isinstance(v, dict):
            continue
        if isinstance(v, float):
            lines.append(f"{k:24s}: {v:.4f}")
        else:
            lines.append(f"{k:24s}: {v}")
    return lines


def _write_episode_segment(
    writer: _FFmpegWriter,
    episode: ArenaEpisodeResult,
    cfg: VideoRenderConfig,
    *,
    include_title: bool = True,
    include_summary: bool = True,
) -> None:
    fps = max(1, int(cfg.fps))
    step_frames = max(1, int(round(cfg.step_duration_sec * fps)))
    prompt = episode.steps[0].instruction if episode.steps else ""

    if include_title and cfg.title_sec > 0.0:
        t_im = _compose_title_card(
            suite=episode.suite,
            title=f"{episode.suite.replace('_', ' ').title()} - {episode.episode_id}",
            subtitle=cfg.model_label or cfg.subtitle or "unjev ParticleGAN Agent",
            prompt=prompt,
            width=cfg.width,
            height=cfg.height,
        )
        writer.write_frame(t_im, repeat=max(1, int(round(cfg.title_sec * fps))))

    total = len(episode.steps)
    for i, rec in enumerate(episode.steps):
        # Hold pre-action frame with reticle/particle overlay (65% of step), then after_frame (35%) if present
        # (skip duplicate post-frame on final step when episode.final_frame_rgb will render the terminal hold).
        pre_im = compose_step_frame(
            rec.frame_rgb,
            suite=episode.suite,
            step_idx=rec.step_idx + 1,
            total_steps=total,
            action=rec.action,
            instruction=rec.instruction,
            legal=rec.legal,
            hit=rec.hit,
            badge=rec.badge,
            hud_stats=rec.hud_stats,
            config=cfg,
            episode_label=episode.episode_id,
        )
        is_dup_final = (i == total - 1) and (episode.final_frame_rgb is not None)
        if rec.after_frame_rgb is not None and step_frames >= 4 and not is_dup_final:
            pre_n = max(1, int(round(step_frames * 0.65)))
            post_n = max(1, step_frames - pre_n)
            post_im = compose_step_frame(
                rec.after_frame_rgb,
                suite=episode.suite,
                step_idx=rec.step_idx + 1,
                total_steps=total,
                action=None,
                instruction=rec.instruction,
                legal=rec.legal,
                hit=rec.hit,
                badge=rec.badge,
                hud_stats=rec.hud_stats,
                config=cfg,
                episode_label=episode.episode_id,
            )
            writer.write_frame(pre_im, repeat=pre_n)
            writer.write_frame(post_im, repeat=post_n)
        else:
            writer.write_frame(pre_im, repeat=step_frames)

    if episode.final_frame_rgb is not None:
        last_hud = episode.steps[-1].hud_stats if episode.steps else {}
        fin_im = compose_step_frame(
            episode.final_frame_rgb,
            suite=episode.suite,
            step_idx=total,
            total_steps=total,
            action=None,
            instruction=prompt,
            legal=episode.success,
            hit=episode.success,
            badge="SUCCESS" if episode.success else (episode.termination_reason or "END").upper(),
            hud_stats=last_hud,
            config=cfg,
            episode_label=episode.episode_id,
        )
        writer.write_frame(fin_im, repeat=max(1, int(round(0.9 * fps))))

    if include_summary and cfg.summary_sec > 0.0:
        outcome = "SUCCESS" if episode.success else f"ENDED: {episode.termination_reason or 'INCOMPLETE'}"
        s_im = _compose_summary_card(
            title=f"{episode.suite.replace('_', ' ').title()} - {episode.episode_id}",
            outcome_text=outcome,
            success=episode.success,
            metric_lines=_format_episode_metric_lines(episode),
            subtitle=cfg.model_label or cfg.subtitle,
            width=cfg.width,
            height=cfg.height,
        )
        writer.write_frame(s_im, repeat=max(1, int(round(cfg.summary_sec * fps))))


def render_episode_video(
    episode: ArenaEpisodeResult,
    out_path: Path | str,
    config: VideoRenderConfig | None = None,
) -> Path:
    """Render a single ArenaEpisodeResult to a crisp 1280x720 yuv420p +faststart H.264 MP4."""
    cfg = config or VideoRenderConfig()
    out = Path(out_path)
    with _FFmpegWriter(out, width=cfg.width, height=cfg.height, fps=cfg.fps) as writer:
        _write_episode_segment(writer, episode, cfg, include_title=True, include_summary=True)
    return out


def render_suite_reel(
    episodes: Sequence[ArenaEpisodeResult],
    out_path: Path | str,
    *,
    title: str = "",
    summary_lines: Sequence[str] = (),
    config: VideoRenderConfig | None = None,
) -> Path:
    """Stitch multiple Arena episodes into one 1280x720 highlight reel MP4 with title & closing scorecard."""
    cfg = config or VideoRenderConfig()
    out = Path(out_path)
    fps = max(1, int(cfg.fps))
    suite = episodes[0].suite if episodes else "arena"
    prompt = episodes[0].steps[0].instruction if (episodes and episodes[0].steps) else ""

    with _FFmpegWriter(out, width=cfg.width, height=cfg.height, fps=fps) as writer:
        if cfg.title_sec > 0.0:
            t_im = _compose_title_card(
                suite=suite,
                title=title or f"{suite.replace('_', ' ').title()} Arena Reel ({len(episodes)} eps)",
                subtitle=cfg.model_label or cfg.subtitle or "unjev Generalization Arena",
                prompt=prompt,
                width=cfg.width,
                height=cfg.height,
            )
            writer.write_frame(t_im, repeat=max(1, int(round(cfg.title_sec * fps))))

        for ep in episodes:
            _write_episode_segment(
                writer,
                ep,
                cfg,
                include_title=(len(episodes) > 1),
                include_summary=False,
            )

        if cfg.summary_sec > 0.0:
            wins = sum(1 for e in episodes if e.success)
            lines = list(summary_lines) if summary_lines else [
                f"Episodes rendered: {len(episodes)}  |  Successes: {wins}/{len(episodes)}",
                *[
                    f"  {e.episode_id}: {'PASS' if e.success else 'FAIL'} ({e.num_steps} steps, {e.termination_reason})"
                    for e in episodes[:6]
                ],
            ]
            outcome_txt = (
                f"SUITE SUMMARY ({len(episodes)} REEL EPS)"
                if summary_lines
                else (f"{wins}/{len(episodes)} PASSED" if episodes else "SUMMARY")
            )
            s_im = _compose_summary_card(
                title=title or f"{suite.replace('_', ' ').title()} Summary",
                outcome_text=outcome_txt,
                success=(wins > 0),
                metric_lines=lines,
                subtitle=cfg.model_label or cfg.subtitle,
                width=cfg.width,
                height=cfg.height,
            )
            writer.write_frame(s_im, repeat=max(1, int(round(cfg.summary_sec * fps))))
    return out


# Ergonomic aliases
render_episode_mp4 = render_episode_video
render_suite_reel_mp4 = render_suite_reel

__all__ = [
    "compose_step_frame",
    "render_episode_mp4",
    "render_episode_video",
    "render_suite_reel",
    "render_suite_reel_mp4",
]
