"""Parallel headless-Chromium Playwright dataset generator for unjev/sm browser train/val/holdout."""

from __future__ import annotations

import hashlib
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from unjev.sm_env.browser_env import PlaywrightBrowserEnv, sample_sm_action_from_valid
from unjev.sm_env.schema import SM_HEIGHT, SM_WIDTH, SmEpisodeSpec
from unjev.sm_env.web_apps import generate_browser_episode

BROWSER_SPLIT_SEED_BASES: dict[str, int] = {
    "train": 100_000,
    "val": 1_100_000,
    "browser_holdout": 2_100_000,
}

# Balanced mix across all 6 Chromium web-app families (exercises CLICK, TYPE, SCROLL, KEY, DONE!)
BROWSER_FAMILY_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("web_form_submit", 0.22),
    ("web_search_enter", 0.18),
    ("web_scroll_click", 0.16),
    ("web_modal_dialog", 0.14),
    ("web_settings_multi", 0.14),
    ("web_minesweeper", 0.16),
)

BROWSER_OOD_TEXT_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("web_form_submit", 0.50),
    ("web_search_enter", 0.50),
)


def _alloc_families(total: int, weights: tuple[tuple[str, float], ...]) -> list[str]:
    fams: list[str] = []
    used = 0
    for i, (f, w) in enumerate(weights):
        c = (total - used) if i == len(weights) - 1 else int(round(total * w))
        used += c
        fams.extend([f] * c)
    return fams


def generate_browser_episode_specs(
    split: str,
    bucket_plans: list[tuple[str, int, tuple[tuple[str, float], ...]]],
    used_signatures: set[str],
) -> list[SmEpisodeSpec]:
    base_seed = BROWSER_SPLIT_SEED_BASES[split]
    prefix = {"train": "br_tr", "val": "br_va", "browser_holdout": "br_te"}[split]
    episodes: list[SmEpisodeSpec] = []
    counter = 0

    for bucket, count, weights in bucket_plans:
        fams = _alloc_families(count, weights)
        shuf = random.Random(base_seed + 997 * (1 + len(episodes)))
        shuf.shuffle(fams)
        for fam in fams:
            eid = f"{prefix}_{counter:05d}"
            seed = base_seed + counter
            ep: SmEpisodeSpec | None = None
            for retry in range(32):
                cand = generate_browser_episode(
                    episode_id=eid,
                    split=split,
                    holdout_bucket=bucket,
                    seed=seed + retry * 50_000,
                    task_family=fam,
                )
                if cand.canonical_signature not in used_signatures:
                    ep = cand
                    used_signatures.add(cand.canonical_signature)
                    break
            if ep is None:
                raise RuntimeError(f"Could not generate unique browser episode {eid} ({fam})")
            episodes.append(ep)
            counter += 1
    return episodes


def _rollout_browser_chunk(args: tuple[list[dict[str, Any]], str, int]) -> list[dict[str, Any]]:
    """Worker process: launch ONE headless Chromium browser and unroll an entire chunk of episodes."""
    ep_dicts, out_root_str, max_extra_modes = args
    from unjev.vlm.visual101m import compute_instruction_span

    out_root = Path(out_root_str)
    rows: list[dict[str, Any]] = []

    with PlaywrightBrowserEnv(width=SM_WIDTH, height=SM_HEIGHT) as env:
        for ep_d in ep_dicts:
            ep = SmEpisodeSpec.from_dict(ep_d)
            rng = random.Random(ep.seed ^ 0x4A1B2C3D)
            img_dir = out_root / "images" / ep.split
            img_dir.mkdir(parents=True, exist_ok=True)

            img, _ = env.reset(ep)
            max_guard = ep.optimal_steps + 6

            for t in range(max_guard):
                valids = env.get_valid_actions(ep, span_computer=compute_instruction_span)
                if not valids:
                    raise RuntimeError(f"No valid actions for browser ep {ep.episode_id} at step {t}")

                rel_img = f"images/{ep.split}/{ep.episode_id}_s{t}.png"
                img_path = out_root / rel_img
                img.save(img_path, format="PNG", compress_level=3)
                img_hash = hashlib.sha256(img.tobytes()).hexdigest()[:24]

                ordered = list(valids)
                rng.shuffle(ordered)
                primary_valid = ordered[0]
                primary_act = sample_sm_action_from_valid(rng, primary_valid)
                valids_dicts = [v.to_dict() for v in valids]
                mine_bboxes = [
                    [round(float(c), 5) for c in bb] for bb in env.get_mine_bboxes()
                ]

                def _row(suffix: str, act, is_alt: bool) -> dict[str, Any]:
                    return {
                        "row_id": -1,
                        "step_id": f"{ep.episode_id}_s{t}{suffix}",
                        "episode_id": ep.episode_id,
                        "step_idx": t,
                        "split": ep.split,
                        "source": "playwright_browser",
                        "holdout_bucket": ep.holdout_bucket,
                        "task_family": ep.task_family,
                        "subtype": str(ep.app_config.get("subtype") or ep.theme),
                        "theme": ep.theme,
                        "image_path": rel_img,
                        "image_hash": img_hash,
                        "width": SM_WIDTH,
                        "height": SM_HEIGHT,
                        "instruction": ep.instruction,
                        "action": act.to_dict(),
                        "valid_actions": valids_dicts,
                        "mine_bboxes": mine_bboxes,
                        "is_multimodal_discrete": len(valids) >= 2,
                        "is_alt_mode": is_alt,
                        "meta": {"theme": ep.theme, "flipped": bool(ep.app_config.get("flipped", False))},
                    }

                rows.append(_row("", primary_act, is_alt=False))

                # Balanced alt-mode rows on train split sharing the exact same Chromium screenshot!
                if max_extra_modes > 0 and len(ordered) >= 2:
                    for mi, alt_v in enumerate(ordered[1 : 1 + max_extra_modes], start=1):
                        rows.append(_row(f"_m{mi}", sample_sm_action_from_valid(rng, alt_v), is_alt=True))

                img, _, info = env.step(primary_act)
                if info["terminated"]:
                    if not info["goal_satisfied"]:
                        raise RuntimeError(f"Browser oracle failed on {ep.episode_id}: {info}")
                    break

    return rows


def render_browser_episodes_parallel(
    episodes: list[SmEpisodeSpec],
    out_root: Path,
    max_extra_modes: int = 0,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Render & unroll browser episodes across parallel headless Chromium worker processes."""
    if not episodes:
        return []
    ep_dicts = [e.to_dict() for e in episodes]
    n_workers = max(1, min(workers, len(ep_dicts), os.cpu_count() or 1))
    if n_workers == 1 or len(ep_dicts) <= 8:
        return _rollout_browser_chunk((ep_dicts, str(out_root), max_extra_modes))

    chunk_size = max(1, (len(ep_dicts) + n_workers - 1) // n_workers)
    chunks = [
        (ep_dicts[i : i + chunk_size], str(out_root), max_extra_modes)
        for i in range(0, len(ep_dicts), chunk_size)
    ]
    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for part in pool.map(_rollout_browser_chunk, chunks):
            all_rows.extend(part)
    return all_rows
