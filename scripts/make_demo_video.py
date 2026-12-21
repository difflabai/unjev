#!/usr/bin/env python3
"""Generate a broadcast-quality 1280x720 30FPS H.264 team demo video of `unjev` playing MineOS live.

All rollouts are executed LIVE on unseen `test_holdout` episodes using a trained HyperGAN EMA checkpoint
(`UnjevGenerator` + `ParticlePrior` + `UnjevCritic`) paired with live frozen BF16 `JevFeatureEncoder`.
All Observatory timelapse frames and closing scorecard numbers are read directly from real run artifacts.

Usage:
  CUDA_VISIBLE_DEVICES=1 python scripts/make_demo_video.py \
      --vocab-run runs/mineos-xs-vocab-v3 --vocab-checkpoint best \
      --vocab-summary runs/mineos-xs-vocab-v3/holdout_eval_step5000/holdout_summary.json \
      --char-summary runs/mineos-xs-char-v3/holdout_eval_step4750/holdout_summary.json \
      --data-root data/unjev/xs \
      --out demos/unjev_mineos_demo.mp4 --device cuda:0
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

# Allow importing load_unjev_checkpoint / UnjevAgentPolicy from sibling scripts/eval_holdout.py
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_holdout import UnjevAgentPolicy, load_unjev_checkpoint, resolve_checkpoint_path  # noqa: E402
from unjev.data.loader import MineOSEpisodeDataset  # noqa: E402
from unjev.env.renderer import render_state  # noqa: E402
from unjev.env.schema import Action, EpisodeSpec, UIState, ValidAction, sanitize_text  # noqa: E402
from unjev.env.simulator import get_valid_actions, is_goal_satisfied, is_terminal_failure, step_state  # noqa: E402
from unjev.env.themes import load_font  # noqa: E402
from unjev.vlm.encoder import get_shared_jev_encoder  # noqa: E402

# ---------------------------------------------------------------------------
# Video & Visual Constants (1280x720, 30 FPS)
# ---------------------------------------------------------------------------
W, H = 1280, 720
FPS = 30

# Palette (modern dark studio slate)
BG_TOP = (10, 14, 24)
BG_BOT = (14, 20, 34)
GRID_LINE = (20, 29, 48)
CARD_BG = (19, 27, 45)
CARD_BG_ALT = (24, 34, 56)
CARD_BORDER = (44, 60, 92)
TEXT_WHITE = (244, 248, 255)
TEXT_SOFT = (188, 202, 224)
TEXT_MUTED = (128, 146, 178)
CYAN = (56, 189, 248)
CYAN_DIM = (22, 78, 112)
EMERALD = (34, 197, 94)
EMERALD_DIM = (18, 76, 46)
AMBER = (245, 158, 11)
AMBER_DIM = (92, 58, 14)
VIOLET = (168, 85, 247)
VIOLET_DIM = (64, 34, 102)
ROSE = (244, 63, 94)

# Font helpers (verified system fonts)
_FONT_SEMI = "/usr/share/fonts/open-sans/OpenSans-Semibold.ttf"
_FONT_REG = "/usr/share/fonts/open-sans/OpenSans-Regular.ttf"
_FONT_BOLD = "/usr/share/fonts/open-sans/OpenSans-Bold.ttf"
_FONT_MONO = "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Regular.ttf"


def _font(kind: str, size: int):
    from PIL import ImageFont

    path = {
        "bold": _FONT_BOLD,
        "semi": _FONT_SEMI,
        "reg": _FONT_REG,
        "mono": _FONT_MONO,
    }.get(kind, _FONT_REG)
    if Path(path).is_file():
        return ImageFont.truetype(path, size=size)
    return load_font("OpenSans", size, bold=(kind == "bold"))


def _ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int, max_lines: int = 3) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = w
            if len(lines) == max_lines - 1:
                break
    else:
        lines.append(cur)
        return lines
    # Pack remaining words into last line with ellipsis if needed
    rest_idx = sum(len(l.split()) for l in lines)
    rem = " ".join(words[rest_idx:])
    while rem and draw.textlength(rem + "...", font=font) > max_w and len(rem) > 4:
        rem = rem[:-1]
    if rest_idx < len(words) and draw.textlength(" ".join(words[rest_idx:]), font=font) > max_w:
        lines.append(rem.rstrip() + "...")
    else:
        lines.append(" ".join(words[rest_idx:]))
    return lines[:max_lines]


def _make_base_canvas() -> Image.Image:
    """Create crisp 1280x720 dark studio background with vertical gradient and subtle grid."""
    y_grad = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    top = np.array(BG_TOP, dtype=np.float32)[None, None, :]
    bot = np.array(BG_BOT, dtype=np.float32)[None, None, :]
    arr = (top * (1.0 - y_grad) + bot * y_grad).astype(np.uint8)
    arr = np.broadcast_to(arr, (H, W, 3)).copy()
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for gx in range(0, W, 40):
        draw.line([(gx, 0), (gx, H)], fill=GRID_LINE, width=1)
    for gy in range(0, H, 40):
        draw.line([(0, gy), (W, gy)], fill=GRID_LINE, width=1)
    return img


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    text: str,
    font,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    border: tuple[int, int, int] | None = None,
    pad_x: int = 12,
    pad_y: int = 5,
) -> tuple[int, int, int, int]:
    tw = int(math.ceil(draw.textlength(text, font=font)))
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    th = bbox[3] - bbox[1]
    rect = (x0, y0, x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y)
    draw.rounded_rectangle(rect, radius=max(6, (rect[3] - rect[1]) // 2), fill=bg, outline=border, width=1 if border else 0)
    draw.text(((rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2), text, font=font, fill=fg, anchor="mm")
    return rect


def _draw_cursor(draw: ImageDraw.ImageDraw, x: float, y: float, scale: float = 1.0, pressed: bool = False) -> None:
    """Draw a crisp vector desktop arrow cursor with dark outline."""
    s = scale * (0.90 if pressed else 1.0)
    pts = [
        (0.0, 0.0),
        (0.0, 22.0),
        (5.5, 17.0),
        (9.5, 25.0),
        (13.0, 23.5),
        (9.0, 15.5),
        (16.0, 15.5),
    ]
    poly = [(x + px * s, y + py * s) for (px, py) in pts]
    # Subtle drop shadow
    sh = [(px + 2.0, py + 2.0) for (px, py) in poly]
    draw.polygon(sh, fill=(0, 0, 0, 130))
    draw.polygon(poly, fill=(255, 255, 255, 255), outline=(12, 18, 28, 255))
    # Thick outline pass for legibility on white UI panels
    for i in range(len(poly)):
        draw.line([poly[i], poly[(i + 1) % len(poly)]], fill=(12, 18, 28, 255), width=2)


# ---------------------------------------------------------------------------
# Live Closed-Loop Rollout Recording & Curated Episode Selection
# ---------------------------------------------------------------------------
@dataclass
class RecordedStep:
    step_idx: int
    state_before: UIState
    state_after: UIState
    valid_actions: list[ValidAction]
    particles: list[Action]
    critic_scores: list[float]
    chosen_idx: int
    chosen_action: Action
    event: str
    hit_widget_id: str
    goal_satisfied: bool
    n_valid_particles: int
    n_modes_hit: int
    n_modes_total: int


@dataclass
class RecordedEpisode:
    slot_title: str
    slot_subtitle: str
    episode: EpisodeSpec
    steps: list[RecordedStep]
    strict_success: bool
    has_multimodal_split: bool
    max_modes_hit: int


def _record_live_episode(
    ep: EpisodeSpec,
    policy: UnjevAgentPolicy,
    n_particles: int = 16,
    critic_rerank: bool = True,
    extra_step_slack: int = 2,
) -> RecordedEpisode:
    """Execute one real live closed-loop rollout on `ep` and record every step & K=16 particle cloud."""
    state = copy.deepcopy(ep.initial_state)
    max_steps = ep.optimal_steps + extra_step_slack
    recorded_steps: list[RecordedStep] = []
    max_modes_hit = 0
    has_multimodal_split = False

    for t in range(max_steps):
        img384 = render_state(state, size=384, supersample=2)
        valids = get_valid_actions(state, ep.goal)
        out = policy(img384, ep.instruction, n_particles=n_particles)
        if isinstance(out, tuple):
            particles, scores = out
        else:
            particles, scores = out, [0.0] * len(out)

        if critic_rerank and scores:
            chosen_idx = max(range(len(scores)), key=lambda i: scores[i])
        else:
            chosen_idx = 0
        chosen = particles[chosen_idx]

        # Count particle validity & discrete mode coverage
        n_valid_p = sum(1 for p in particles if any(v.matches(p) for v in valids))
        hit_modes = set()
        for p in particles:
            for v in valids:
                if v.matches(p):
                    hit_modes.add(v.mode_id)
                    break
        n_modes_hit = len(hit_modes)
        if len(valids) >= 2 and n_modes_hit >= 2:
            has_multimodal_split = True
        max_modes_hit = max(max_modes_hit, n_modes_hit)

        next_state, info = step_state(state, ep.goal, chosen)
        recorded_steps.append(
            RecordedStep(
                step_idx=t,
                state_before=copy.deepcopy(state),
                state_after=copy.deepcopy(next_state),
                valid_actions=list(valids),
                particles=list(particles),
                critic_scores=[float(s) for s in scores],
                chosen_idx=chosen_idx,
                chosen_action=chosen,
                event=info.event,
                hit_widget_id=info.hit_widget_id,
                goal_satisfied=info.goal_satisfied,
                n_valid_particles=n_valid_p,
                n_modes_hit=n_modes_hit,
                n_modes_total=len(valids),
            )
        )
        state = next_state
        if info.terminated or is_terminal_failure(state):
            break

    strict = bool(is_goal_satisfied(state, ep.goal) and state.done_called)
    return RecordedEpisode(
        slot_title="",
        slot_subtitle="",
        episode=ep,
        steps=recorded_steps,
        strict_success=strict,
        has_multimodal_split=has_multimodal_split,
        max_modes_hit=max_modes_hit,
    )


def select_demo_episodes(
    episodes: Sequence[EpisodeSpec],
    policy: UnjevAgentPolicy,
    n_particles: int = 16,
    max_scan_per_slot: int = 35,
) -> list[RecordedEpisode]:
    """Curate 5 diverse, 100%-real winning live closed-loop test_holdout rollouts."""

    def _find_best(
        candidates: Sequence[EpisodeSpec],
        title: str,
        subtitle: str,
        prefer_fn,
    ) -> RecordedEpisode:
        fallback: RecordedEpisode | None = None
        for ep in list(candidates)[:max_scan_per_slot]:
            rec = _record_live_episode(ep, policy, n_particles=n_particles, critic_rerank=True)
            if not rec.strict_success:
                continue
            rec.slot_title = title
            rec.slot_subtitle = subtitle
            if fallback is None:
                fallback = rec
            if prefer_fn(rec):
                return rec
        if fallback is not None:
            return fallback
        raise RuntimeError(f"Could not find a live winning test_holdout rollout for slot {title!r}")

    # Slot 1: in_dist 5x5 Minesweeper Clear with multi-safe-tile K=16 particle diversity
    c1 = [e for e in episodes if e.holdout_bucket == "in_dist" and e.task_family == "minesweeper_clear" and e.is_multimodal_discrete]
    rec1 = _find_best(
        c1,
        title="Minesweeper Clear (5x5)",
        subtitle="Unseen holdout board  •  Multi-safe-tile particle diversity",
        prefer_fn=lambda r: r.has_multimodal_split and len(r.steps) in (3, 4, 5) and r.max_modes_hit >= 2,
    )

    # Slot 2: ood_visual unseen Dark Neon / Retro Amber + unseen font + 6x6 Minesweeper!
    c2_6x6 = [
        e
        for e in episodes
        if e.holdout_bucket == "ood_visual"
        and e.task_family == "minesweeper_clear"
        and e.initial_state.board is not None
        and e.initial_state.board.rows == 6
    ]
    c2_all = c2_6x6 + [
        e for e in episodes if e.holdout_bucket == "ood_visual" and e.task_family == "minesweeper_clear" and e not in c2_6x6
    ]
    rec2 = _find_best(
        c2_all,
        title="OOD Visual: 6x6 Minesweeper",
        subtitle="Unseen theme + unseen font + unseen 6x6 grid size",
        prefer_fn=lambda r: (
            r.episode.initial_state.board is not None
            and r.episode.initial_state.board.rows == 6
            and len(r.steps) <= 5
        ),
    )
    if rec2.episode.initial_state.board is not None and rec2.episode.initial_state.board.rows != 6:
        rec2.slot_title = "OOD Visual: Minesweeper"
        rec2.slot_subtitle = f"Unseen theme ({rec2.episode.initial_state.theme}) + unseen font ({rec2.episode.initial_state.font})"
    else:
        rec2.slot_subtitle = f"Unseen {rec2.episode.initial_state.theme} + {rec2.episode.initial_state.font} + 6x6 grid"

    # Slot 3: click_then_type (prefer distractor_focused so focus visibly transfers!)
    c3 = [e for e in episodes if e.holdout_bucket == "in_dist" and e.task_family == "click_then_type"]
    c3_dist = [e for e in c3 if e.goal.subtype == "distractor_focused"] + [e for e in c3 if e.goal.subtype != "distractor_focused"]
    rec3 = _find_best(
        c3_dist,
        title="Click Field -> Type Text",
        subtitle="Transfers focus from distractor box, then types exact target",
        prefer_fn=lambda r: len(r.steps) == 3 and r.episode.goal.subtype == "distractor_focused",
    )

    # Slot 4: Full 4-step dialog_workflow (CLICK -> TYPE -> CLICK Submit/Defuse/Save -> DONE)
    c4_ood = [e for e in episodes if e.holdout_bucket == "ood_visual" and e.task_family == "dialog_workflow"]
    c4_id = [e for e in episodes if e.holdout_bucket == "in_dist" and e.task_family == "dialog_workflow"]
    # Prefer in_dist defuse/highscore (or ood_visual) with crisp 4-step trajectory
    c4_pref = [e for e in c4_id if e.goal.subtype in ("defuse", "highscore")] + c4_ood + c4_id
    rec4 = _find_best(
        c4_pref,
        title="Full Click -> Type -> Submit",
        subtitle="4-step closed-loop dialog workflow to completion",
        prefer_fn=lambda r: len(r.steps) == 4 and r.episode.goal.subtype in ("defuse", "highscore"),
    )

    # Slot 5: Multi-target settings (multi-button or multi-checkbox with K=16 particle cloud!)
    c5 = [e for e in episodes if e.holdout_bucket in ("in_dist", "ood_visual") and e.task_family == "settings_multitarget"]
    c5_ordered = [e for e in c5 if e.holdout_bucket == "ood_visual"] + [e for e in c5 if e.holdout_bucket == "in_dist"]
    rec5 = _find_best(
        c5_ordered,
        title="Multi-Target Settings UI",
        subtitle="Multiple valid targets  •  K=16 ParticleGAN distribution",
        prefer_fn=lambda r: r.has_multimodal_split and len(r.steps) == r.episode.optimal_steps,
    )

    return [rec1, rec2, rec3, rec4, rec5]


# ---------------------------------------------------------------------------
# Scene Renderers
# ---------------------------------------------------------------------------
def _render_title_scene(base: Image.Image, n_frames: int = 75) -> tuple[list[Image.Image], Image.Image]:
    """Scene 1: Studio dark title card with gentle floating ParticleGAN particle constellation."""
    rng = np.random.default_rng(7)
    n_pts = 48
    pts_x = rng.uniform(60, W - 60, size=n_pts)
    pts_y = rng.uniform(60, H - 60, size=n_pts)
    vx = rng.uniform(-0.45, 0.45, size=n_pts)
    vy = rng.uniform(-0.35, 0.35, size=n_pts)
    radii = rng.uniform(2.5, 6.0, size=n_pts)
    cols = [CYAN if i % 3 != 0 else EMERALD for i in range(n_pts)]

    f_badge = _font("bold", 15)
    f_hero = _font("bold", 72)
    f_sub = _font("semi", 32)
    f_mono = _font("mono", 22)
    f_foot = _font("reg", 19)

    frames: list[Image.Image] = []
    for fi in range(n_frames):
        alpha_in = _ease_out_cubic(min(1.0, fi / 18.0))
        alpha_out = 1.0 if fi < n_frames - 10 else max(0.0, (n_frames - 1 - fi) / 9.0)
        fade = alpha_in * alpha_out

        frame = base.convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)

        # Gentle drifting constellation particles + soft neighbor links
        cx = pts_x + vx * fi
        cy = pts_y + vy * fi
        for i in range(n_pts):
            for j in range(i + 1, n_pts):
                d = math.hypot(cx[i] - cx[j], cy[i] - cy[j])
                if d < 135.0:
                    la = int(42 * (1.0 - d / 135.0) * fade)
                    draw.line([(cx[i], cy[i]), (cx[j], cy[j])], fill=(56, 189, 248, la), width=1)
        for i in range(n_pts):
            r = radii[i]
            c = cols[i]
            draw.ellipse([cx[i] - r * 2.2, cy[i] - r * 2.2, cx[i] + r * 2.2, cy[i] + r * 2.2], fill=(c[0], c[1], c[2], int(28 * fade)))
            draw.ellipse([cx[i] - r, cy[i] - r, cx[i] + r, cy[i] + r], fill=(c[0], c[1], c[2], int(150 * fade)))

        # Center glass card
        card = (150, 145, W - 150, H - 145)
        draw.rounded_rectangle(card, radius=20, fill=(14, 21, 36, int(225 * fade)), outline=(56, 189, 248, int(110 * fade)), width=2)

        # Top pill
        badge_txt = "HYPERGAN 2.5   •   PARTICLEGAN UNIFIED_V20   •   FROZEN JEV-VISION-0.8B"
        bw = int(draw.textlength(badge_txt, font=f_badge)) + 32
        bx0 = (W - bw) // 2
        draw.rounded_rectangle([bx0, 188, bx0 + bw, 220], radius=16, fill=(22, 46, 74, int(235 * fade)), outline=(56, 189, 248, int(160 * fade)), width=1)
        draw.text((W // 2, 204), badge_txt, font=f_badge, fill=(*CYAN, int(255 * fade)), anchor="mm")

        # Hero title + subtitle
        draw.text((W // 2, 290), "unjev", font=f_hero, fill=(*TEXT_WHITE, int(255 * fade)), anchor="mm")
        draw.text((W // 2, 362), "ParticleGAN Computer-Use Agent", font=f_sub, fill=(*CYAN, int(255 * fade)), anchor="mm")

        # Formula pill
        formula = "G(screenshot, particle z, instruction)  ->  CLICK(x, y) | TYPE(text) | DONE()"
        fw = int(draw.textlength(formula, font=f_mono)) + 44
        fx0 = (W - fw) // 2
        draw.rounded_rectangle([fx0, 412, fx0 + fw, 460], radius=12, fill=(10, 16, 28, int(240 * fade)), outline=(52, 74, 112, int(220 * fade)), width=1)
        draw.text((W // 2, 436), formula, font=f_mono, fill=(*EMERALD, int(255 * fade)), anchor="mm")

        # Footer subtitle
        draw.text(
            (W // 2, 514),
            "Live closed-loop rollouts on unseen MineOS holdout tasks  •  Zero faked trajectories",
            font=f_foot,
            fill=(*TEXT_SOFT, int(235 * fade)),
            anchor="mm",
        )

        out = Image.alpha_composite(frame, ov).convert("RGB")
        frames.append(out)

    return frames, frames[n_frames // 2]


def _load_val_curve(run_dir: Path) -> dict[int, dict[str, float]]:
    """Parse real HyperGAN summary.json evaluations into {step: {metric_name: value}}."""
    s_path = run_dir / "summary.json"
    if not s_path.is_file():
        return {}
    s = json.loads(s_path.read_text(encoding="utf-8"))
    by_step: dict[int, dict[str, float]] = {}
    for item in s.get("evaluations", []):
        st = int(item["step"])
        name = str(item["metric"]).split("/")[-1]
        by_step.setdefault(st, {})[name] = float(item["value"])
    return by_step


def _find_preview_comparison(run_dir: Path, step: int) -> Path | None:
    cands = sorted((run_dir / "previews").glob(f"*step{step:08d}*/comparison.png"))
    return cands[-1] if cands else None


def _render_observatory_timelapse(
    base: Image.Image,
    run_dir: Path,
    steps: Sequence[int] = (250, 500, 1000, 2500, 5000),
    frames_per_step: int = 24,
) -> tuple[list[Image.Image], Image.Image]:
    """Scene 2: Real HyperGAN Observatory preview progression + real val accuracy curve."""
    val_curve = _load_val_curve(run_dir)
    all_steps_sorted = sorted(val_curve.keys())

    # Load real comparison.png images and crop header (24px) + 2 crisp rows (2*256px) -> 768x536
    # Wait: pick top 2 rows cleanly so header (`GT Overlay | Agent Pred | 16-Particle Cloud`) stays intact!
    snapshots: list[tuple[int, Image.Image]] = []
    for st in steps:
        p = _find_preview_comparison(run_dir, st)
        if p is None:
            continue
        raw = Image.open(p).convert("RGB")
        # Crop header + top 2 rows (y=0..536) for huge razor-sharp 720p legibility!
        crop_h = min(raw.height, 24 + 2 * 256)
        cropped = raw.crop((0, 0, raw.width, crop_h))
        snapshots.append((st, cropped))

    if not snapshots:
        return [], base.copy()

    f_hdr = _font("bold", 24)
    f_sub = _font("reg", 16)
    f_pill = _font("bold", 15)
    f_card_lbl = _font("bold", 13)
    f_big = _font("bold", 34)
    f_stat_lbl = _font("semi", 14)
    f_stat_val = _font("mono", 18)
    f_axis = _font("mono", 12)

    def _compose_step_frame(cur_step: int, snap_img: Image.Image) -> Image.Image:
        img = base.copy()
        draw = ImageDraw.Draw(img)

        # Header bar
        draw.rectangle([0, 0, W, 68], fill=(13, 19, 32))
        draw.line([(0, 68), (W, 68)], fill=CARD_BORDER, width=1)
        draw.text((36, 24), "HyperGAN Live Observatory", font=f_hdr, fill=TEXT_WHITE, anchor="lm")
        draw.text((36, 49), "Real training progression on MineOS (GT Overlay  |  Agent Pred  |  16-Particle Cloud)", font=f_sub, fill=TEXT_SOFT, anchor="lm")
        _draw_pill(draw, W - 230, 18, f"STEP {cur_step:,} / 5,000", f_pill, bg=CYAN_DIM, fg=CYAN, border=CYAN, pad_x=16, pad_y=6)

        # Left card: Real Observatory comparison crop (scaled crisp to 804x561)
        left_card = (32, 86, 856, 686)
        draw.rounded_rectangle(left_card, radius=14, fill=CARD_BG, outline=CARD_BORDER, width=2)
        target_w = 804
        target_h = int(round(snap_img.height * (target_w / snap_img.width)))
        if target_h > 578:
            target_h = 578
            target_w = int(round(snap_img.width * (target_h / snap_img.height)))
        resized = snap_img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        px = left_card[0] + (left_card[2] - left_card[0] - target_w) // 2
        py = left_card[1] + (left_card[3] - left_card[1] - target_h) // 2
        img.paste(resized, (px, py))
        draw.rectangle([px - 1, py - 1, px + target_w, py + target_h], outline=CARD_BORDER, width=1)

        # Right telemetry card: real Val Curve + exact step metrics
        rc = (876, 86, W - 32, 686)
        draw.rounded_rectangle(rc, radius=14, fill=CARD_BG, outline=CARD_BORDER, width=2)
        rx0, ry0, rx1, ry1 = rc
        draw.text((rx0 + 22, ry0 + 24), "LIVE VAL METRICS (992 UNSEEN STEPS)", font=f_card_lbl, fill=CYAN, anchor="lm")

        cur_m = val_curve.get(cur_step, {})
        exact_v = cur_m.get("exact_step_match", 0.0) * 100.0
        draw.text((rx0 + 22, ry0 + 66), f"{exact_v:5.1f}%", font=f_big, fill=EMERALD, anchor="lm")
        draw.text((rx0 + 165, ry0 + 68), "Val Exact Match", font=f_stat_lbl, fill=TEXT_SOFT, anchor="lm")

        # 2x2 real metric tiles
        tiles = [
            ("Action Type", f"{cur_m.get('action_type_acc', 0.0) * 100:.1f}%", CYAN),
            ("Click-in-BBox", f"{cur_m.get('click_in_bbox', 0.0) * 100:.1f}%", CYAN),
            ("Minesweeper", f"{cur_m.get('minesweeper_exact_match', 0.0) * 100:.1f}%", EMERALD),
            ("Text Exact", f"{cur_m.get('text_exact', 0.0) * 100:.1f}%", AMBER),
        ]
        tw = (rx1 - rx0 - 56) // 2
        th = 64
        for idx, (lbl, val, col) in enumerate(tiles):
            r = idx // 2
            c = idx % 2
            tx0 = rx0 + 22 + c * (tw + 12)
            ty0 = ry0 + 106 + r * (th + 12)
            draw.rounded_rectangle([tx0, ty0, tx0 + tw, ty0 + th], radius=10, fill=CARD_BG_ALT, outline=CARD_BORDER, width=1)
            draw.text((tx0 + 14, ty0 + 20), lbl, font=f_stat_lbl, fill=TEXT_MUTED, anchor="lm")
            draw.text((tx0 + 14, ty0 + 44), val, font=f_stat_val, fill=col, anchor="lm")

        # Real val exact_step_match learning curve plot (steps 250..5000)
        plot = (rx0 + 26, ry0 + 278, rx1 - 24, ry0 + 506)
        draw.rounded_rectangle(plot, radius=10, fill=(12, 18, 30), outline=CARD_BORDER, width=1)
        draw.text((plot[0] + 12, plot[1] + 18), "Val Exact Match vs Training Step", font=f_axis, fill=TEXT_SOFT, anchor="lm")

        px0, py0, px1, py1 = plot[0] + 38, plot[1] + 36, plot[2] - 16, plot[3] - 28
        for pct in (0, 25, 50, 75, 100):
            yy = py1 - int((py1 - py0) * (pct / 100.0))
            draw.line([(px0, yy), (px1, yy)], fill=(28, 40, 64), width=1)
            draw.text((px0 - 6, yy), f"{pct}", font=f_axis, fill=TEXT_MUTED, anchor="rm")
        draw.text((px0, py1 + 14), "0", font=f_axis, fill=TEXT_MUTED, anchor="mm")
        draw.text(((px0 + px1) // 2, py1 + 14), "2.5k", font=f_axis, fill=TEXT_MUTED, anchor="mm")
        draw.text((px1, py1 + 14), "5k", font=f_axis, fill=TEXT_MUTED, anchor="mm")

        # Draw full faint curve & bright curve up to cur_step
        def _pt(st: int, val: float) -> tuple[int, int]:
            x = px0 + int((px1 - px0) * min(1.0, st / 5000.0))
            y = py1 - int((py1 - py0) * max(0.0, min(1.0, val)))
            return (x, y)

        all_pts = [_pt(st, val_curve[st].get("exact_step_match", 0.0)) for st in all_steps_sorted if "exact_step_match" in val_curve[st]]
        if len(all_pts) >= 2:
            draw.line(all_pts, fill=(40, 62, 92), width=2)
        active_pts = [_pt(st, val_curve[st].get("exact_step_match", 0.0)) for st in all_steps_sorted if st <= cur_step and "exact_step_match" in val_curve[st]]
        if len(active_pts) >= 2:
            draw.line(active_pts, fill=EMERALD, width=3)
        if active_pts:
            cx, cy = active_pts[-1]
            draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=EMERALD, outline=TEXT_WHITE, width=2)

        # Bottom step progress stepper (evenly spaced milestone dots -> zero label overlap!)
        bar_y = ry1 - 44
        bar_x0, bar_x1 = rx0 + 36, rx1 - 36
        draw.line([(bar_x0, bar_y), (bar_x1, bar_y)], fill=CARD_BORDER, width=3)
        cur_idx = steps.index(cur_step) if cur_step in steps else 0
        n_st = max(1, len(steps) - 1)
        prog_x = bar_x0 + int((bar_x1 - bar_x0) * (cur_idx / float(n_st)))
        draw.line([(bar_x0, bar_y), (prog_x, bar_y)], fill=CYAN, width=3)
        for s_i, st in enumerate(steps):
            sx = bar_x0 + int((bar_x1 - bar_x0) * (s_i / float(n_st)))
            reached = s_i <= cur_idx
            r = 6 if s_i == cur_idx else 4
            draw.ellipse([sx - r, bar_y - r, sx + r, bar_y + r], fill=CYAN if reached else CARD_BORDER, outline=TEXT_WHITE if s_i == cur_idx else None)
            if st >= 1000:
                lbl = f"{st // 1000}k" if st % 1000 == 0 else f"{st / 1000:.1f}k"
            else:
                lbl = str(st)
            draw.text((sx, bar_y + 18), lbl, font=f_axis, fill=TEXT_WHITE if s_i == cur_idx else TEXT_MUTED, anchor="mm")

        return img

    rendered_snaps = [_compose_step_frame(st, snap) for st, snap in snapshots]
    frames: list[Image.Image] = []
    xfade = 5
    for idx, cur_im in enumerate(rendered_snaps):
        # Hold steady frames
        hold = frames_per_step - (xfade if idx < len(rendered_snaps) - 1 else 0)
        for _ in range(hold):
            frames.append(cur_im)
        # Smooth crossfade to next snapshot
        if idx < len(rendered_snaps) - 1:
            nxt_im = rendered_snaps[idx + 1]
            for k in range(1, xfade + 1):
                frames.append(Image.blend(cur_im, nxt_im, k / float(xfade + 1)))

    # Keyframe: last snapshot (Step 5000!)
    return frames, rendered_snaps[-1]


def _format_step_outcome(step: RecordedStep) -> str:
    ev = step.event
    if ev == "revealed":
        return f"revealed {step.hit_widget_id}"
    if ev == "won":
        return "BOARD CLEARED!"
    if ev == "focused":
        return f"focused {step.hit_widget_id.replace('input_', '')}"
    if ev == "typed":
        return f'typed "{step.chosen_action.text}"'
    if ev == "toggled":
        return f"toggled {step.hit_widget_id.replace('chk_', '')}"
    if ev == "clicked_button":
        return f"clicked {step.hit_widget_id.replace('btn_', '')}"
    if ev == "done":
        return "SOLVED!" if step.goal_satisfied else "done"
    return ev


def _render_episode_frames(
    base: Image.Image,
    rec: RecordedEpisode,
    ep_num: int,
    total_eps: int,
) -> tuple[list[Image.Image], Image.Image]:
    """Scene 3: Render one complete live closed-loop holdout episode with crisp cursor & particle animations."""
    ep = rec.episode
    VP = 608  # native 2x-supersampled crisp viewport size!
    VP_X0, VP_Y0 = 36, 76

    f_hdr = _font("bold", 22)
    f_ep_id = _font("mono", 14)
    f_pill = _font("bold", 13)
    f_lbl = _font("bold", 12)
    f_instr = _font("bold", 21)
    f_act = _font("bold", 24)
    f_mono = _font("mono", 16)
    f_mono_sm = _font("mono", 14)
    f_log = _font("mono", 15)
    f_banner = _font("bold", 28)

    # Pre-render base screenshots for each step at native 608x608 for silky-smooth rendering
    before_imgs = [render_state(st.state_before, size=VP, supersample=2) for st in rec.steps]
    after_imgs = [render_state(st.state_after, size=VP, supersample=2) for st in rec.steps]

    def _compose_frame(
        vp_img: Image.Image,
        cur_step_idx: int,
        phase_overlay_fn,
        completed_steps: int,
        solved_flash: float = 0.0,
    ) -> Image.Image:
        img = base.copy()
        draw = ImageDraw.Draw(img)

        # Top header bar (y=0..58)
        draw.rectangle([0, 0, W, 58], fill=(13, 19, 32))
        draw.line([(0, 58), (W, 58)], fill=CARD_BORDER, width=1)
        _draw_pill(draw, 36, 15, f"DEMO {ep_num} / {total_eps}", f_pill, bg=CYAN_DIM, fg=CYAN, border=CYAN, pad_x=10, pad_y=4)
        draw.text((150, 29), rec.slot_title, font=f_hdr, fill=TEXT_WHITE, anchor="lm")
        # Subtle episode ID right next to title
        tw_title = int(draw.textlength(rec.slot_title, font=f_hdr))
        draw.text((164 + tw_title, 30), f"[{ep.episode_id}]", font=f_ep_id, fill=TEXT_MUTED, anchor="lm")

        # Right-side holdout bucket & critic badges
        if ep.holdout_bucket == "ood_visual":
            b_txt, b_bg, b_fg, b_bd = "HOLDOUT: OOD VISUAL", AMBER_DIM, AMBER, AMBER
        elif ep.holdout_bucket == "ood_text":
            b_txt, b_bg, b_fg, b_bd = "HOLDOUT: OOD TEXT", VIOLET_DIM, VIOLET, VIOLET
        else:
            b_txt, b_bg, b_fg, b_bd = "HOLDOUT: IN-DIST", CYAN_DIM, CYAN, CYAN
        _draw_pill(draw, W - 404, 15, b_txt, f_pill, bg=b_bg, fg=b_fg, border=b_bd, pad_x=11, pad_y=4)
        _draw_pill(draw, W - 210, 15, "K=16 CRITIC RERANK", f_pill, bg=VIOLET_DIM, fg=VIOLET, border=VIOLET, pad_x=11, pad_y=4)

        # Left stage: Viewport frame + RGBA dynamic overlay
        border_col = EMERALD if solved_flash > 0.1 else CARD_BORDER
        draw.rounded_rectangle([VP_X0 - 4, VP_Y0 - 4, VP_X0 + VP + 4, VP_Y0 + VP + 4], radius=10, fill=(10, 14, 24), outline=border_col, width=3 if solved_flash > 0.1 else 2)
        vp_rgba = vp_img.convert("RGBA")
        ov = Image.new("RGBA", (VP, VP), (0, 0, 0, 0))
        ov_draw = ImageDraw.Draw(ov)
        if phase_overlay_fn is not None:
            phase_overlay_fn(ov_draw)
        if solved_flash > 0.01:
            sa = int(235 * min(1.0, solved_flash))
            bw, bh = 310, 56
            bx0 = (VP - bw) // 2
            by0 = VP - bh - 24
            ov_draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=14, fill=(16, 158, 80, sa), outline=(255, 255, 255, sa), width=2)
            ov_draw.text((VP // 2, by0 + bh // 2), "DONE()  •  SOLVED!", font=f_banner, fill=(255, 255, 255, sa), anchor="mm")
        vp_final = Image.alpha_composite(vp_rgba, ov).convert("RGB")
        img.paste(vp_final, (VP_X0, VP_Y0))

        # Right telemetry panel (x=672..1244, y=76..684)
        rx0, rx1 = 672, W - 36
        rw = rx1 - rx0

        # Card 1: Instruction (y=76..184)
        c1 = (rx0, 76, rx1, 184)
        draw.rounded_rectangle(c1, radius=12, fill=CARD_BG, outline=CARD_BORDER, width=1)
        draw.text((rx0 + 20, c1[1] + 22), "NATURAL LANGUAGE INSTRUCTION", font=f_lbl, fill=TEXT_MUTED, anchor="lm")
        ilines = _wrap_text(draw, f'"{ep.instruction}"', f_instr, rw - 40, max_lines=2)
        for li, line in enumerate(ilines):
            draw.text((rx0 + 20, c1[1] + 54 + li * 30), line, font=f_instr, fill=TEXT_WHITE, anchor="lm")

        # Card 2: Current ParticleGAN Agent Decision (y=198..410)
        st = rec.steps[cur_step_idx]
        c2 = (rx0, 198, rx1, 410)
        draw.rounded_rectangle(c2, radius=12, fill=CARD_BG, outline=CARD_BORDER, width=1)
        draw.text((rx0 + 20, c2[1] + 22), "G(SCREENSHOT, PARTICLE Z, INSTRUCTION)  ->  ACTION", font=f_lbl, fill=CYAN, anchor="lm")

        act = st.chosen_action
        act_col = CYAN if act.type == "click" else (AMBER if act.type == "type" else EMERALD)
        draw.rounded_rectangle([rx0 + 20, c2[1] + 40, rx1 - 20, c2[1] + 92], radius=10, fill=(11, 17, 30), outline=act_col, width=2)
        draw.text((rx0 + 36, c2[1] + 66), act.canonical_str(), font=f_act, fill=act_col, anchor="lm")

        # Critic score & particle diversity row
        best_d = st.critic_scores[st.chosen_idx] if st.critic_scores else 0.0
        min_d = min(st.critic_scores) if st.critic_scores else 0.0
        max_d = max(st.critic_scores) if st.critic_scores else 0.0
        draw.text((rx0 + 20, c2[1] + 118), "CRITIC D(a*)", font=f_lbl, fill=TEXT_MUTED, anchor="lm")
        draw.text((rx0 + 20, c2[1] + 140), f"{best_d:+.2f}  (range {min_d:+.2f}..{max_d:+.2f})", font=f_mono_sm, fill=VIOLET, anchor="lm")

        draw.text((rx0 + 300, c2[1] + 118), "K=16 PARTICLES", font=f_lbl, fill=TEXT_MUTED, anchor="lm")
        mode_txt = f"{st.n_valid_particles}/16 valid"
        if st.n_modes_total >= 2:
            mode_txt += f"  •  {st.n_modes_hit}/{st.n_modes_total} modes"
        draw.text((rx0 + 300, c2[1] + 140), mode_txt, font=f_mono_sm, fill=EMERALD if st.n_valid_particles >= 12 else CYAN, anchor="lm")

        # Particle vote bar over {CLICK, TYPE, DONE}
        n_p = max(1, len(st.particles))
        c_cnt = sum(1 for p in st.particles if p.type == "click")
        t_cnt = sum(1 for p in st.particles if p.type == "type")
        d_cnt = sum(1 for p in st.particles if p.type == "done")
        bar_y0, bar_y1 = c2[1] + 172, c2[1] + 190
        bx0, bx1 = rx0 + 20, rx1 - 20
        bw_tot = bx1 - bx0
        draw.rounded_rectangle([bx0, bar_y0, bx1, bar_y1], radius=5, fill=(12, 18, 30))
        cur_bx = bx0
        for cnt, col in ((c_cnt, CYAN), (t_cnt, AMBER), (d_cnt, EMERALD)):
            seg_w = int(round(bw_tot * (cnt / n_p)))
            if seg_w > 0:
                draw.rectangle([cur_bx, bar_y0, min(bx1, cur_bx + seg_w), bar_y1], fill=col)
                cur_bx += seg_w
        draw.text(
            (rx0 + 20, c2[1] + 162),
            f"PARTICLE VOTES:  CLICK {c_cnt}/16   •   TYPE {t_cnt}/16   •   DONE {d_cnt}/16",
            font=f_lbl,
            fill=TEXT_SOFT,
            anchor="lm",
        )

        # Card 3: Live Closed-Loop Step Trace (y=424..684)
        c3 = (rx0, 424, rx1, 684)
        draw.rounded_rectangle(c3, radius=12, fill=CARD_BG, outline=CARD_BORDER, width=1)
        draw.text((rx0 + 20, c3[1] + 22), f"LIVE CLOSED-LOOP ROLLOUT  ({rec.slot_subtitle})", font=f_lbl, fill=TEXT_MUTED, anchor="lm")

        for si, s_item in enumerate(rec.steps[:6]):
            ly = c3[1] + 54 + si * 36
            ix = rx0 + 24
            if si < completed_steps:
                # Crisp vector emerald checkmark (zero mono font glyph issues!)
                draw.line([(ix - 5, ly), (ix - 1, ly + 4), (ix + 6, ly - 5)], fill=EMERALD, width=3, joint="curve")
                tcol = TEXT_WHITE
                suffix = f" -> {_format_step_outcome(s_item)}"
            elif si == cur_step_idx:
                draw.rounded_rectangle([rx0 + 12, ly - 14, rx1 - 12, ly + 14], radius=6, fill=(22, 38, 62))
                # Crisp vector cyan play triangle
                draw.polygon([(ix - 4, ly - 5), (ix - 4, ly + 5), (ix + 5, ly)], fill=CYAN)
                tcol = CYAN
                suffix = " (live...)"
            else:
                draw.ellipse([ix - 2, ly - 2, ix + 2, ly + 2], fill=TEXT_MUTED)
                tcol = TEXT_MUTED
                suffix = ""

            if si <= cur_step_idx:
                line_txt = f"t={si}: {s_item.chosen_action.canonical_str()}{suffix}"
                if len(line_txt) > 54:
                    line_txt = line_txt[:51] + "..."
                draw.text((rx0 + 38, ly), line_txt, font=f_log, fill=tcol, anchor="lm")
            else:
                draw.text((rx0 + 38, ly), f"t={si}: ...", font=f_log, fill=TEXT_MUTED, anchor="lm")

        return img

    frames: list[Image.Image] = []
    keyframe: Image.Image | None = None
    cursor_x, cursor_y = 0.50 * VP, 0.50 * VP

    # Brief 10-frame intro pause showing initial holdout screen
    intro_frame = _compose_frame(before_imgs[0], 0, None, completed_steps=0)
    for _ in range(10):
        frames.append(intro_frame)

    for si, st in enumerate(rec.steps):
        act = st.chosen_action
        b_img = before_imgs[si]
        a_img = after_imgs[si]

        if act.type == "click":
            tx, ty = act.x * VP, act.y * VP

            # Phase A (10 frames): Fade in subtle valid target outlines + K=16 ParticleGAN cloud
            for f in range(10):
                p = _ease_out_cubic((f + 1) / 10.0)

                def _ov_cloud(od: ImageDraw.ImageDraw, prog=p, step=st, cx=cursor_x, cy=cursor_y):
                    # Subtle emerald outlines around valid targets so viewer sees multimodal options
                    for va in step.valid_actions:
                        if va.type == "click" and va.bbox[2] > va.bbox[0]:
                            r = [int(va.bbox[0] * VP), int(va.bbox[1] * VP), int(va.bbox[2] * VP), int(va.bbox[3] * VP)]
                            od.rectangle(r, fill=(34, 197, 94, int(36 * prog)), outline=(34, 197, 94, int(200 * prog)), width=2)
                    # K=16 ParticleGAN cloud
                    for pi, pt in enumerate(step.particles):
                        if pt.type == "click":
                            px, py = pt.x * VP, pt.y * VP
                            rad = 6.5 * prog
                            is_sel = pi == step.chosen_idx
                            col = EMERALD if is_sel else CYAN
                            od.ellipse([px - rad * 1.9, py - rad * 1.9, px + rad * 1.9, py + rad * 1.9], fill=(*col, int(55 * prog)))
                            od.ellipse([px - rad, py - rad, px + rad, py + rad], fill=(*col, int(225 * prog)), outline=(10, 14, 24, int(240 * prog)), width=2)
                    _draw_cursor(od, cx, cy)

                fr = _compose_frame(b_img, si, _ov_cloud, completed_steps=si)
                frames.append(fr)
                if f == 9 and (keyframe is None or (len(st.valid_actions) >= 2 and st.n_modes_hit >= 2)):
                    keyframe = fr

            # Phase B (12 frames): Smooth cubic-eased cursor glide from (cursor_x, cursor_y) to (tx, ty)
            sx, sy = cursor_x, cursor_y
            for f in range(12):
                p = _ease_in_out_cubic((f + 1) / 12.0)
                gx = sx + (tx - sx) * p
                gy = sy + (ty - sy) * p

                def _ov_glide(od: ImageDraw.ImageDraw, cur_x=gx, cur_y=gy, step=st):
                    for va in step.valid_actions:
                        if va.type == "click" and va.bbox[2] > va.bbox[0]:
                            r = [int(va.bbox[0] * VP), int(va.bbox[1] * VP), int(va.bbox[2] * VP), int(va.bbox[3] * VP)]
                            od.rectangle(r, fill=(34, 197, 94, 30), outline=(34, 197, 94, 180), width=2)
                    for pi, pt in enumerate(step.particles):
                        if pt.type == "click":
                            px, py = pt.x * VP, pt.y * VP
                            is_sel = pi == step.chosen_idx
                            col = EMERALD if is_sel else CYAN
                            rad = 7.5 if is_sel else 5.5
                            od.ellipse([px - rad, py - rad, px + rad, py + rad], fill=(*col, 215), outline=(10, 14, 24, 235), width=2)
                    # Highlight chosen ring
                    od.ellipse([tx - 15, ty - 15, tx + 15, ty + 15], outline=(*EMERALD, 235), width=3)
                    _draw_cursor(od, cur_x, cur_y)

                frames.append(_compose_frame(b_img, si, _ov_glide, completed_steps=si))
            cursor_x, cursor_y = tx, ty

            # Phase C (12 frames): Click ripple + live transition to next rendered UI state!
            for f in range(12):
                p = (f + 1) / 12.0
                use_after = f >= 3
                show_img = a_img if use_after else b_img

                def _ov_ripple(od: ImageDraw.ImageDraw, prog=p, pressed=(f < 4)):
                    rr = 8 + prog * 36
                    ra = int(235 * (1.0 - prog))
                    od.ellipse([tx - rr, ty - rr, tx + rr, ty + rr], outline=(*CYAN, ra), width=4)
                    od.ellipse([tx - rr * 0.6, ty - rr * 0.6, tx + rr * 0.6, ty + rr * 0.6], outline=(*EMERALD, ra), width=2)
                    _draw_cursor(od, tx, ty, pressed=pressed)

                frames.append(_compose_frame(show_img, si, _ov_ripple, completed_steps=si + (1 if use_after else 0)))

        elif act.type == "type":
            word = act.text
            # Character-by-character typing reveal directly inside the focused MineOS input box!
            n_chars = max(1, len(word))
            frames_per_char = max(3, min(5, 22 // n_chars))
            for ci in range(1, n_chars + 1):
                partial_state = copy.deepcopy(st.state_before)
                fw = partial_state.focused_widget()
                if fw is not None:
                    fw.text = word[:ci]
                p_img = render_state(partial_state, size=VP, supersample=2) if ci < n_chars else a_img

                def _ov_type(od: ImageDraw.ImageDraw, typed=word[:ci], cx=cursor_x, cy=cursor_y):
                    bw, bh = 280, 42
                    bx0 = (VP - bw) // 2
                    by0 = VP - bh - 14
                    od.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=10, fill=(217, 119, 6, 232), outline=(255, 255, 255, 235), width=2)
                    od.text((VP // 2, by0 + bh // 2), f'TYPE: "{typed}|"', font=_font("mono", 20), fill=(255, 255, 255, 255), anchor="mm")
                    _draw_cursor(od, cx, cy)

                fr = _compose_frame(p_img, si, _ov_type, completed_steps=si + (1 if ci == n_chars else 0))
                for _ in range(frames_per_char):
                    frames.append(fr)
                if ci == n_chars and keyframe is None:
                    keyframe = fr

            # Brief hold showing final typed box + green ACCEPTED! banner
            hold_fr = _compose_frame(a_img, si, lambda od: _draw_cursor(od, cursor_x, cursor_y), completed_steps=si + 1)
            for _ in range(8):
                frames.append(hold_fr)

        else:
            # DONE() celebration banner
            for f in range(24):
                flash = _ease_out_cubic(min(1.0, (f + 1) / 8.0))
                fr = _compose_frame(
                    a_img,
                    si,
                    lambda od: _draw_cursor(od, cursor_x, cursor_y),
                    completed_steps=si + 1,
                    solved_flash=flash,
                )
                frames.append(fr)
                if f == 12 and keyframe is None:
                    keyframe = fr

    return frames, (keyframe if keyframe is not None else frames[-1])


def _render_closing_scorecard(
    base: Image.Image,
    vocab_summary: dict[str, Any],
    char_summary: dict[str, Any] | None,
    n_frames: int = 120,
) -> tuple[list[Image.Image], Image.Image]:
    """Scene 4: Closing verified holdout metrics card pulled strictly from holdout_summary.json files."""
    f_title = _font("bold", 34)
    f_sub = _font("reg", 18)
    f_sec = _font("bold", 14)
    f_hdr = _font("bold", 16)
    f_row = _font("semi", 17)
    f_val = _font("mono", 18)
    f_foot = _font("reg", 15)

    def _pct(d: dict[str, Any] | None, *keys: str) -> str:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return "—"
            cur = cur[k]
        if cur is None:
            return "—"
        return f"{float(cur) * 100.0:.1f}%"

    def _num(d: dict[str, Any] | None, *keys: str, fmt: str = "{:.2f}") -> str:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return "—"
            cur = cur[k]
        if cur is None:
            return "—"
        return fmt.format(float(cur))

    # Extract exact verified numbers from holdout_summary.json (supports top-level or nested offline keys)
    vo_off = vocab_summary.get("offline_k1_and_diversity") or vocab_summary.get("offline_cached", {}).get("offline_k1_and_diversity", {})
    vo_rr = vocab_summary.get("offline_k16_critic_rerank") or vocab_summary.get("offline_cached", {}).get("offline_k16_critic_rerank", {})
    vo_cl = vocab_summary.get("closed_loop_k16_critic_rerank") or vocab_summary.get("closed_loop_k1") or {}

    ch_off = (char_summary or {}).get("offline_k1_and_diversity") or (char_summary or {}).get("offline_cached", {}).get("offline_k1_and_diversity", {})
    ch_rr = (char_summary or {}).get("offline_k16_critic_rerank") or (char_summary or {}).get("offline_cached", {}).get("offline_k16_critic_rerank", {})
    ch_cl = (char_summary or {}).get("closed_loop_k16_critic_rerank") or (char_summary or {}).get("closed_loop_k1") or {}

    rows = [
        ("OFFLINE HOLDOUT (1,634 unseen steps)", None, None, None),
        ("Action Type Accuracy (K=1 / K=16 Rerank)", f"{_pct(vo_off, 'overall', 'action_type_acc')} / {_pct(vo_rr, 'overall', 'action_type_acc')}", f"{_pct(ch_off, 'overall', 'action_type_acc')} / {_pct(ch_rr, 'overall', 'action_type_acc')}", CYAN),
        ("Click-in-BBox Hit Rate (K=1 / K=16 Rerank)", f"{_pct(vo_off, 'overall', 'click_in_bbox')} / {_pct(vo_rr, 'overall', 'click_in_bbox')}", f"{_pct(ch_off, 'overall', 'click_in_bbox')} / {_pct(ch_rr, 'overall', 'click_in_bbox')}", CYAN),
        ("Exact Match — In-Dist / OOD Visual (K=16 Rerank)", f"{_pct(vo_rr, 'by_bucket', 'in_dist', 'exact_step_match')} / {_pct(vo_rr, 'by_bucket', 'ood_visual', 'exact_step_match')}", f"{_pct(ch_rr, 'by_bucket', 'in_dist', 'exact_step_match')} / {_pct(ch_rr, 'by_bucket', 'ood_visual', 'exact_step_match')}", EMERALD),
        ("Minesweeper Exact Match / Mine-Hit Rate", f"{_pct(vo_rr, 'by_family', 'minesweeper_clear', 'exact_step_match')} / {_pct(vo_rr, 'overall', 'offline_mine_hit_rate')}", f"{_pct(ch_rr, 'by_family', 'minesweeper_clear', 'exact_step_match')} / {_pct(ch_rr, 'overall', 'offline_mine_hit_rate')}", AMBER),
        ("LIVE CLOSED-LOOP ROLLOUTS (500 holdout episodes, K=16 argmax D)", None, None, None),
        ("Minesweeper Win Rate (5x5 + unseen 6x6 OOD)", _pct(vo_cl, "overall", "minesweeper_win_rate"), _pct(ch_cl, "overall", "minesweeper_win_rate"), EMERALD),
        ("Strict Completion — In-Dist Holdout (250 eps)", _pct(vo_cl, "by_bucket", "in_dist", "strict_completion_rate"), _pct(ch_cl, "by_bucket", "in_dist", "strict_completion_rate"), EMERALD),
        ("Strict Completion — OOD Visual Holdout (150 eps)", _pct(vo_cl, "by_bucket", "ood_visual", "strict_completion_rate"), _pct(ch_cl, "by_bucket", "ood_visual", "strict_completion_rate"), AMBER),
        ("Multi-Target Settings / Step Efficiency (1.00=opt)", f"{_pct(vo_cl, 'by_family', 'settings_multitarget', 'strict_completion_rate')} / {_num(vo_cl, 'overall', 'mean_step_efficiency')}", f"{_pct(ch_cl, 'by_family', 'settings_multitarget', 'strict_completion_rate')} / {_num(ch_cl, 'overall', 'mean_step_efficiency')}", TEXT_WHITE),
    ]

    def _compose(fade: float) -> Image.Image:
        img = base.convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)
        a = int(255 * fade)

        # Header
        draw.text((W // 2, 54), "Verified Unseen Holdout Results", font=f_title, fill=(*TEXT_WHITE, a), anchor="mm")
        draw.text(
            (W // 2, 92),
            "500 Live Playable Holdout Episodes (1,634 Steps)  •  Zero Train/Val Overlap  •  Frozen Jev-Vision-0.8B",
            font=f_sub,
            fill=(*TEXT_SOFT, a),
            anchor="mm",
        )

        # Main table card
        card = (68, 124, W - 68, H - 72)
        draw.rounded_rectangle(card, radius=16, fill=(*CARD_BG, int(240 * fade)), outline=(*CARD_BORDER, a), width=2)
        cx0, cy0, cx1, cy1 = card

        # Column headers
        col_metric = cx0 + 28
        col_vocab = cx0 + 690
        col_char = cx0 + 950
        draw.rectangle([cx0 + 2, cy0 + 2, cx1 - 2, cy0 + 50], fill=(24, 36, 60, int(245 * fade)))
        draw.text((col_metric, cy0 + 26), "METRIC", font=f_hdr, fill=(*TEXT_SOFT, a), anchor="lm")
        draw.text((col_vocab, cy0 + 26), "vocab-v3 (5k steps)", font=f_hdr, fill=(*CYAN, a), anchor="mm")
        draw.text((col_char, cy0 + 26), "char-v3 (open-vocab)", font=f_hdr, fill=(*VIOLET, a), anchor="mm")

        y = cy0 + 66
        for label, v_val, c_val, col in rows:
            if v_val is None:
                # Section divider bar
                draw.rectangle([cx0 + 16, y - 12, cx1 - 16, y + 14], fill=(16, 26, 44, int(240 * fade)))
                draw.text((col_metric, y + 1), label, font=f_sec, fill=(*CYAN, a), anchor="lm")
                y += 38
            else:
                draw.line([(cx0 + 20, y + 22), (cx1 - 20, y + 22)], fill=(30, 44, 70, int(180 * fade)), width=1)
                draw.text((col_metric, y), label, font=f_row, fill=(*TEXT_WHITE, a), anchor="lm")
                draw.text((col_vocab, y), v_val, font=f_val, fill=(*(col or TEXT_WHITE), a), anchor="mm")
                draw.text((col_char, y), c_val, font=f_val, fill=(*(col or TEXT_WHITE), a), anchor="mm")
                y += 45

        draw.text(
            (W // 2, H - 36),
            "HyperGAN 2.5 Observatory + ParticleGAN unified_v20 + IntelligenceLab/Jev-Vision-0.8B  •  data/unjev/xs",
            font=f_foot,
            fill=(*TEXT_MUTED, a),
            anchor="mm",
        )
        return Image.alpha_composite(img, ov).convert("RGB")

    frames: list[Image.Image] = []
    full = _compose(1.0)
    for fi in range(n_frames):
        if fi < 15:
            frames.append(_compose(_ease_out_cubic((fi + 1) / 15.0)))
        else:
            frames.append(full)
    return frames, full


# ---------------------------------------------------------------------------
# FFmpeg Streaming Encoder & CLI
# ---------------------------------------------------------------------------
class FFmpegWriter:
    def __init__(self, out_path: Path, width: int = W, height: int = H, fps: int = FPS) -> None:
        self.out_path = out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.frame_count = 0

    def write(self, img: Image.Image) -> None:
        assert self.proc.stdin is not None
        if img.size != (W, H):
            img = img.resize((W, H), resample=Image.Resampling.LANCZOS)
        self.proc.stdin.write(img.convert("RGB").tobytes())
        self.frame_count += 1

    def write_all(self, imgs: Sequence[Image.Image]) -> None:
        for im in imgs:
            self.write(im)

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build 1280x720 30FPS H.264 team demo video of unjev on MineOS holdout.")
    p.add_argument("--vocab-run", type=Path, default=Path("runs/mineos-xs-vocab-v3"))
    p.add_argument("--vocab-checkpoint", type=str, default="best")
    p.add_argument("--vocab-summary", type=Path, required=True, help="Verified holdout_summary.json for vocab-v3.")
    p.add_argument("--char-summary", type=Path, default=None, help="Optional verified holdout_summary.json for char-v3.")
    p.add_argument("--data-root", type=Path, default=Path("data/unjev/xs"))
    p.add_argument("--out", type=Path, default=Path("demos/unjev_mineos_demo.mp4"))
    p.add_argument("--keyframes-dir", type=Path, default=Path("demos/keyframes"))
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 1. Load verified holdout summaries
    vocab_summary = json.loads(args.vocab_summary.read_text(encoding="utf-8"))
    char_summary = json.loads(args.char_summary.read_text(encoding="utf-8")) if (args.char_summary and args.char_summary.is_file()) else None

    # 2. Load trained EMA checkpoint + critic + live frozen BF16 JevFeatureEncoder
    ckpt_path = resolve_checkpoint_path(args.vocab_run, args.vocab_checkpoint)
    print(f"[demo] Loading checkpoint {ckpt_path} onto {device}...")
    generator, prior, critic, meta = load_unjev_checkpoint(ckpt_path, device=device)
    print(f"[demo] Loaded step={meta['step']} text_head={meta['text_head']} has_critic={meta['has_critic']}")

    encoder = get_shared_jev_encoder(device=device)
    policy = UnjevAgentPolicy(
        generator=generator,
        prior=prior,
        encoder=encoder,
        critic=critic,
        text_head=meta["text_head"],
        device=device,
        seed=args.seed,
    )

    # 3. Curate & record 5 real live closed-loop test_holdout rollouts
    eps = MineOSEpisodeDataset(args.data_root, split="test_holdout").episodes
    print(f"[demo] Scanning {len(eps)} unseen test_holdout episodes for 5 live showcase rollouts...")
    recorded = select_demo_episodes(eps, policy, n_particles=16)
    for i, r in enumerate(recorded, start=1):
        print(
            f"  Slot {i}: {r.slot_title} | ep={r.episode.episode_id} [{r.episode.holdout_bucket}] "
            f"| steps={len(r.steps)} | multimodal_split={r.has_multimodal_split} (max_modes={r.max_modes_hit})"
        )

    # Save auditable demo_trace.json
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.keyframes_dir.mkdir(parents=True, exist_ok=True)
    trace_payload = {
        "checkpoint": str(ckpt_path),
        "checkpoint_step": meta["step"],
        "text_head": meta["text_head"],
        "vocab_summary_path": str(args.vocab_summary),
        "char_summary_path": str(args.char_summary) if args.char_summary else None,
        "episodes": [
            {
                "slot": idx + 1,
                "slot_title": r.slot_title,
                "episode_id": r.episode.episode_id,
                "holdout_bucket": r.episode.holdout_bucket,
                "task_family": r.episode.task_family,
                "theme": r.episode.initial_state.theme,
                "font": r.episode.initial_state.font,
                "instruction": r.episode.instruction,
                "strict_success": r.strict_success,
                "steps": [
                    {
                        "t": s.step_idx,
                        "chosen_action": s.chosen_action.canonical_str(),
                        "event": s.event,
                        "critic_score": round(s.critic_scores[s.chosen_idx], 4) if s.critic_scores else None,
                        "n_valid_particles": s.n_valid_particles,
                        "n_modes_hit": s.n_modes_hit,
                        "n_modes_total": s.n_modes_total,
                    }
                    for s in r.steps
                ],
            }
            for idx, r in enumerate(recorded)
        ],
    }
    trace_path = args.out.parent / "demo_trace.json"
    trace_path.write_text(json.dumps(trace_payload, indent=2) + "\n", encoding="utf-8")

    # 4. Render all 4 scenes and stream directly into libx264 MP4
    base = _make_base_canvas()
    writer = FFmpegWriter(args.out, width=W, height=H, fps=FPS)
    keyframes: list[tuple[str, Image.Image]] = []

    print("[demo] Rendering Scene 1: Title Card...")
    title_frames, kf_title = _render_title_scene(base, n_frames=75)
    writer.write_all(title_frames)
    keyframes.append(("01_title.png", kf_title))

    print("[demo] Rendering Scene 2: HyperGAN Observatory Timelapse...")
    obs_frames, kf_obs = _render_observatory_timelapse(base, args.vocab_run, steps=(250, 500, 1000, 2500, 5000), frames_per_step=24)
    writer.write_all(obs_frames)
    keyframes.append(("02_observatory_timelapse.png", kf_obs))

    ep_kf_names = [
        "03_minesweeper_multimodal.png",
        "04_ood_visual_minesweeper.png",
        "05_click_then_type.png",
        "06_dialog_workflow.png",
        "07_settings_multitarget.png",
    ]
    for idx, rec in enumerate(recorded):
        print(f"[demo] Rendering Scene 3.{idx + 1}: {rec.slot_title} ({rec.episode.episode_id})...")
        ep_frames, kf_ep = _render_episode_frames(base, rec, ep_num=idx + 1, total_eps=len(recorded))
        writer.write_all(ep_frames)
        keyframes.append((ep_kf_names[idx], kf_ep))

    print("[demo] Rendering Scene 4: Closing Verified Results Card...")
    close_frames, kf_close = _render_closing_scorecard(base, vocab_summary, char_summary, n_frames=120)
    writer.write_all(close_frames)
    keyframes.append(("08_closing_scorecard.png", kf_close))

    writer.close()

    for fname, im in keyframes:
        im.save(args.keyframes_dir / fname, format="PNG")

    dt = time.perf_counter() - t0
    dur = writer.frame_count / float(FPS)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"[demo] Done in {dt:.1f}s -> {args.out} ({dur:.2f}s, {writer.frame_count} frames, {size_mb:.2f} MB)")
    print(f"[demo] Keyframes saved to {args.keyframes_dir} ({len(keyframes)} PNGs)")


if __name__ == "__main__":
    main()
