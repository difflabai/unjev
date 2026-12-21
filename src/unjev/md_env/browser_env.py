"""Parallel headless Playwright Chromium 960x576 episode generator for data/unjev/md (Pillars 2 & 3)."""

from __future__ import annotations

import hashlib
import io
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image
from playwright.sync_api import sync_playwright

from unjev.md_env.games import make_md_game
from unjev.md_env.schema import (
    MD_GAME_FAMILIES,
    MD_HEIGHT,
    MD_SEED_BASES,
    MD_WEB_FAMILIES,
    MD_WEB_THEMES,
    MD_WIDTH,
    MdEpisodeSpec,
    build_prev_actions_list,
    horizon_bucket,
)
from unjev.md_env.web_apps import make_md_web_app
from unjev.sm_env.schema import BBox, SmAction
from unjev.vlm.visual101m import compute_instruction_span

# Balanced weights across Pillar-2 long-horizon web apps & Pillar-3 disjoint games
PILLAR2_FAMILY_WEIGHTS: dict[str, float] = {
    "md_project_board": 0.18,
    "md_booking_wizard": 0.18,
    "md_scroll_directory": 0.22,  # extra weight on bidirectional scroll + overshoot recovery!
    "md_multi_form_tabs": 0.16,
    "md_file_manager": 0.12,
    "md_inbox_triage": 0.14,
}

PILLAR3_FAMILY_WEIGHTS: dict[str, float] = {
    "md_checkers": 0.45,
    "md_pair_match": 0.34,
    "md_gate_reflex": 0.21,
}


def generate_md_episode_specs(
    *,
    split: str,
    n_web_episodes: int,
    n_game_episodes: int,
) -> list[MdEpisodeSpec]:
    """Deterministically generate disjoint episode specs for Pillars 2 & 3."""
    base = MD_SEED_BASES[split]
    rng = random.Random(base + 77)
    specs: list[MdEpisodeSpec] = []

    web_fams = list(PILLAR2_FAMILY_WEIGHTS.keys())
    web_wts = [PILLAR2_FAMILY_WEIGHTS[f] for f in web_fams]
    for i in range(n_web_episodes):
        fam = rng.choices(web_fams, weights=web_wts, k=1)[0]
        theme = MD_WEB_THEMES[i % len(MD_WEB_THEMES)]
        seed = base + i
        specs.append(
            MdEpisodeSpec(
                episode_id=f"md_{split}_w_{i:05d}",
                split=split,
                pillar="pillar2_web",
                task_family=fam,
                theme=theme,
                seed=seed,
            )
        )

    game_fams = list(PILLAR3_FAMILY_WEIGHTS.keys())
    game_wts = [PILLAR3_FAMILY_WEIGHTS[f] for f in game_fams]
    for j in range(n_game_episodes):
        fam = rng.choices(game_fams, weights=game_wts, k=1)[0]
        seed = base + 500_000 + j
        specs.append(
            MdEpisodeSpec(
                episode_id=f"md_{split}_g_{j:05d}",
                split=split,
                pillar="pillar3_game",
                task_family=fam,
                theme="game_native",
                seed=seed,
            )
        )
    return specs


def _extract_dom_boxes(page, width: int, height: int) -> dict[str, BBox]:
    raw: dict[str, list[float]] = page.evaluate(
        """() => {
            const out = {};
            for (const el of document.querySelectorAll('[data-uid]')) {
                const uid = el.dataset.uid;
                if (!uid) continue;
                const r = el.getBoundingClientRect();
                if (r.width <= 1 || r.height <= 1) continue;
                out[uid] = [r.left, r.top, r.right, r.bottom];
            }
            return out;
        }"""
    )
    boxes: dict[str, BBox] = {}
    for uid, (x0, y0, x1, y1) in raw.items():
        boxes[uid] = (
            max(0.0, min(1.0, x0 / float(width))),
            max(0.0, min(1.0, y0 / float(height))),
            max(0.0, min(1.0, x1 / float(width))),
            max(0.0, min(1.0, y1 / float(height))),
        )
    return boxes


def _hit_test_uid(page, x_norm: float, y_norm: float, width: int, height: int) -> str:
    uid = page.evaluate(
        """([x, y]) => {
            const el = document.elementFromPoint(x, y);
            if (!el) return '';
            const t = el.closest('[data-uid]');
            return t ? (t.dataset.uid || '') : '';
        }""",
        [float(x_norm) * width, float(y_norm) * height],
    )
    return str(uid or "")


def _render_worker_chunk(args: tuple[list[dict[str, Any]], str, int]) -> list[dict[str, Any]]:
    """Run inside one ProcessPool worker with a single persistent Chromium instance."""
    spec_dicts, out_root_str, max_steps_cap = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out_root = Path(out_root_str)
    all_rows: list[dict[str, Any]] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--disable-gpu", "--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(
            viewport={"width": MD_WIDTH, "height": MD_HEIGHT},
            device_scale_factor=1,
        )
        page = context.new_page()
        page.goto("about:blank", wait_until="load")

        for sd in spec_dicts:
            spec = MdEpisodeSpec(**sd)
            if spec.pillar == "pillar2_web":
                app = make_md_web_app(spec.task_family, seed=spec.seed, theme=spec.theme)
            else:
                app = make_md_game(spec.task_family, seed=spec.seed)

            ep_rows: list[dict[str, Any]] = []
            action_history: list[SmAction] = []
            img_dir = out_root / "images" / spec.split
            img_dir.mkdir(parents=True, exist_ok=True)

            for step_idx in range(max_steps_cap):
                html = app.render_html()
                page.set_content(html, wait_until="load")
                page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")
                dom_boxes = _extract_dom_boxes(page, MD_WIDTH, MD_HEIGHT)
                raw_png = page.screenshot(type="png")
                with Image.open(io.BytesIO(raw_png)) as im:
                    rgb = im.convert("RGB")
                    img_hash = hashlib.sha256(rgb.tobytes()).hexdigest()[:24]
                    rel_path = f"images/{spec.split}/{spec.episode_id}_s{step_idx:02d}.png"
                    rgb.save(out_root / rel_path, format="PNG", compress_level=1)

                act, valids, req_focus, subtype = app.oracle_step(dom_boxes, compute_instruction_span)
                prev_acts = build_prev_actions_list(action_history)

                ep_rows.append(
                    {
                        "row_id": -1,
                        "step_id": f"{spec.episode_id}_s{step_idx:02d}",
                        "episode_id": spec.episode_id,
                        "step_idx": step_idx,
                        "split": spec.split,
                        "source": spec.pillar,
                        "holdout_bucket": "in_dist",
                        "task_family": spec.task_family,
                        "subtype": subtype,
                        "image_path": rel_path,
                        "image_hash": img_hash,
                        "width": MD_WIDTH,
                        "height": MD_HEIGHT,
                        "instruction": app.instruction,
                        "action": act.to_dict(),
                        "valid_actions": [v.to_dict() for v in valids],
                        "is_multimodal_discrete": len(valids) >= 2,
                        "is_alt_mode": False,
                        "horizon_len": 0,  # backfilled below once episode finishes
                        "horizon_bucket": "long",
                        "requires_focus_click": bool(req_focus),
                        "prev_actions": prev_acts,
                        "meta": {"theme": spec.theme, "seed": spec.seed},
                    }
                )

                hit_uid = _hit_test_uid(page, act.x, act.y, MD_WIDTH, MD_HEIGHT) if act.type == "click" else ""
                app.apply(act, hit_uid)
                action_history.append(act)
                if app.done or act.type == "done":
                    break

            h_len = len(ep_rows)
            h_bkt = horizon_bucket(h_len)
            for r in ep_rows:
                r["horizon_len"] = h_len
                r["horizon_bucket"] = h_bkt
            all_rows.extend(ep_rows)

        context.close()
        browser.close()
    return all_rows


def render_md_episodes_parallel(
    specs: list[MdEpisodeSpec],
    out_root: Path,
    *,
    num_workers: int = 8,
    max_steps_cap: int = 20,
) -> list[dict[str, Any]]:
    """Render all Pillar 2 & 3 episode specs at crisp 960x576 across CPU workers."""
    if not specs:
        return []
    workers = max(1, min(int(num_workers), len(specs)))
    spec_dicts = [s.to_dict() for s in specs]
    if workers == 1:
        return _render_worker_chunk((spec_dicts, str(out_root), int(max_steps_cap)))

    chunks: list[list[dict[str, Any]]] = [[] for _ in range(workers)]
    for idx, sd in enumerate(spec_dicts):
        chunks[idx % workers].append(sd)

    out_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_render_worker_chunk, (ch, str(out_root), int(max_steps_cap))) for ch in chunks if ch]
        for fut in as_completed(futs):
            out_rows.extend(fut.result())

    # Restore deterministic episode_id + step_idx ordering
    out_rows.sort(key=lambda r: (r["episode_id"], int(r["step_idx"])))
    return out_rows


__all__ = [
    "PILLAR2_FAMILY_WEIGHTS",
    "PILLAR3_FAMILY_WEIGHTS",
    "generate_md_episode_specs",
    "render_md_episodes_parallel",
]
