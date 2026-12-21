"""Multi-core MineOS dataset builder with strict split separation, previews, and SHA-256 manifest."""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unjev.data.integrity import sha256_file, verify_dataset_integrity
from unjev.env.renderer import make_contact_sheet, render_action_overlay, render_state
from unjev.env.schema import (
    ACTION_DIM_CHAR,
    ACTION_DIM_VOCAB,
    ACTION_TYPES,
    CHAR_VOCAB,
    CHAR_VOCAB_SIZE,
    CORE_WORDS,
    DEFAULT_IMAGE_SIZE,
    EpisodeSpec,
    MAX_TEXT_LEN,
    OOD_FONTS,
    OOD_THEMES,
    OOD_WORDS,
    SCHEMA_VERSION,
    TASK_FAMILIES,
    TRAIN_FONTS,
    TRAIN_THEMES,
    WORD_VOCAB,
    WORD_VOCAB_SIZE,
)
from unjev.env.simulator import (
    CHECKBOX_LABELS,
    INPUT_LABELS,
    generate_episode,
    get_valid_actions,
    sample_action_from_valid,
    step_state,
)

# Disjoint RNG seed namespaces per split (zero cross-split seed collision)
SPLIT_SEED_BASES: dict[str, int] = {
    "train": 100_000,
    "val": 1_100_000,
    "test_holdout": 2_100_000,
}

# Standard task-family mix across train / val / in_dist / ood_visual
DEFAULT_FAMILY_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("minesweeper_clear", 0.30),
    ("direct_type", 0.15),
    ("click_then_type", 0.20),
    ("dialog_workflow", 0.20),
    ("settings_multitarget", 0.15),
)

# Typing-capable families for holdout_ood_text so 100% of ood_text episodes test OOD words
OOD_TEXT_FAMILY_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("direct_type", 0.30),
    ("click_then_type", 0.35),
    ("dialog_workflow", 0.35),
)


@dataclass
class DatasetBuildConfig:
    root_dir: Path = Path("data/unjev/xs")
    image_size: int = DEFAULT_IMAGE_SIZE
    train_episodes: int = 2400
    val_episodes: int = 300
    test_in_dist_episodes: int = 250
    test_ood_visual_episodes: int = 150
    test_ood_text_episodes: int = 100
    max_extra_modes_train: int = 2  # up to 2 extra alt-mode rows for multimodal train states
    workers: int = 16
    generate_previews: bool = True


def _allocate_family_counts(total: int, weights: tuple[tuple[str, float], ...]) -> list[str]:
    """Deterministic exact-quota allocation of task families for an episode count."""
    fams: list[str] = []
    allocated = 0
    for idx, (fam, w) in enumerate(weights):
        if idx == len(weights) - 1:
            cnt = total - allocated
        else:
            cnt = int(round(total * w))
            allocated += cnt
        fams.extend([fam] * cnt)
    return fams


def _rollout_and_render_episode(args: tuple[dict[str, Any], str, int, int]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Worker function: unroll an EpisodeSpec with oracle, save crisp PNGs, return step dicts."""
    ep_dict, root_str, image_size, max_extra_modes = args
    root = Path(root_str)
    ep = EpisodeSpec.from_dict(ep_dict)
    rng = random.Random(ep.seed ^ 0x5A5A1234)

    split = ep.split
    img_dir = root / "images" / split
    img_dir.mkdir(parents=True, exist_ok=True)

    state = ep.initial_state
    step_rows: list[dict[str, Any]] = []
    step_idx = 0
    max_guard = ep.optimal_steps + 6

    while step_idx < max_guard:
        valids = get_valid_actions(state, ep.goal)
        if not valids:
            raise RuntimeError(f"Empty valid actions during build for {ep.episode_id} at step {step_idx}")

        rel_img = f"images/{split}/{ep.episode_id}_s{step_idx}.png"
        img_path = root / rel_img
        img = render_state(state, size=image_size, supersample=2)
        img.save(img_path, format="PNG", compress_level=3)

        # Pick primary valid mode (shuffled so all modes are equally balanced across dataset!)
        ordered_valids = list(valids)
        rng.shuffle(ordered_valids)
        primary_valid = ordered_valids[0]
        primary_action = sample_action_from_valid(rng, primary_valid)

        focused = state.focused_widget()
        ui_summary = {
            "screen_kind": state.screen_kind,
            "focused_widget_id": focused.id if focused is not None else None,
            "status_banner": state.status_banner,
            "num_widgets": len(state.widgets),
            "board_size": [state.board.rows, state.board.cols] if state.board is not None else None,
        }
        valids_dicts = [v.to_dict() for v in valids]
        mine_bboxes: list[list[float]] = []
        if state.board is not None:
            for r in range(state.board.rows):
                for c in range(state.board.cols):
                    if state.board.mines[r][c]:
                        mine_bboxes.append([round(float(x), 5) for x in state.board.cell_bbox(r, c)])

        def _make_row(suffix: str, act, is_alt: bool) -> dict[str, Any]:
            return {
                "row_id": -1,  # assigned deterministically after sorting
                "step_id": f"{ep.episode_id}_s{step_idx}{suffix}",
                "episode_id": ep.episode_id,
                "step_idx": step_idx,
                "split": split,
                "holdout_bucket": ep.holdout_bucket,
                "task_family": ep.task_family,
                "subtype": ep.goal.subtype,
                "theme": state.theme,
                "font": state.font,
                "layout_variant": state.layout_variant,
                "image_path": rel_img,
                "width": image_size,
                "height": image_size,
                "instruction": ep.instruction,
                "action": act.to_dict(instruction=ep.instruction),
                "valid_actions": valids_dicts,
                "mine_bboxes": mine_bboxes,
                "is_multimodal_discrete": len(valids) >= 2,
                "is_alt_mode": is_alt,
                "ui_state_summary": ui_summary,
            }

        step_rows.append(_make_row("", primary_action, is_alt=False))

        # On train split, add balanced alt-mode rows sharing the exact same PNG so ParticleGAN sees
        # multiple valid discrete actions conditioned on the EXACT same screenshot!
        if max_extra_modes > 0 and len(ordered_valids) >= 2:
            for alt_i, alt_valid in enumerate(ordered_valids[1 : 1 + max_extra_modes], start=1):
                alt_action = sample_action_from_valid(rng, alt_valid)
                step_rows.append(_make_row(f"_m{alt_i}", alt_action, is_alt=True))

        state, info = step_state(state, ep.goal, primary_action)
        step_idx += 1
        if info.terminated:
            if not info.goal_satisfied:
                raise RuntimeError(f"Oracle failed to satisfy goal on {ep.episode_id}")
            break

    return ep_dict, step_rows


def _generate_split_episodes(
    split: str,
    bucket_specs: list[tuple[str, int, tuple[tuple[str, float], ...]]],
    used_signatures: set[str],
) -> list[EpisodeSpec]:
    """Generate deterministic unique episodes for a split with zero signature collisions."""
    base_seed = SPLIT_SEED_BASES[split]
    prefix = {"train": "tr", "val": "va", "test_holdout": "te"}[split]

    episodes: list[EpisodeSpec] = []
    ep_counter = 0

    for bucket, count, weights in bucket_specs:
        fams = _allocate_family_counts(count, weights)
        shuf_rng = random.Random(base_seed + 997 * (1 + len(episodes)))
        shuf_rng.shuffle(fams)

        for fam in fams:
            eid = f"{prefix}_{ep_counter:06d}"
            seed = base_seed + ep_counter
            ep: EpisodeSpec | None = None
            for retry in range(32):
                cand = generate_episode(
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
                raise RuntimeError(f"Could not find unique episode signature for {eid} ({fam})")
            episodes.append(ep)
            ep_counter += 1

    return episodes


def _build_previews(root: Path, steps_by_split: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Generate clean visual contact sheets for human inspection."""
    from PIL import Image

    prev_dir = root / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def _pick_diverse(rows: list[dict[str, Any]], k: int, bucket: str | None = None) -> list[dict[str, Any]]:
        filtered = [r for r in rows if (not r["is_alt_mode"]) and (bucket is None or r["holdout_bucket"] == bucket)]
        if not filtered:
            return []
        # Cycle across task families for balanced preview coverage
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for r in filtered:
            by_fam.setdefault(r["task_family"], []).append(r)
        picked: list[dict[str, Any]] = []
        fams = sorted(by_fam.keys())
        idx = 0
        while len(picked) < k and any(by_fam.values()):
            fam = fams[idx % len(fams)]
            if by_fam[fam]:
                # Pick step 0 and occasional terminal DONE steps for visual variety
                picked.append(by_fam[fam].pop(0))
            idx += 1
        return picked[:k]

    def _save_sheet(name: str, rows: list[dict[str, Any]], cols: int, with_overlay: bool) -> None:
        if not rows:
            return
        tiles = []
        rng = random.Random(42)
        for r in rows:
            im = Image.open(root / r["image_path"]).convert("RGB")
            if with_overlay:
                # Synthesize a small valid particle cloud for multimodal preview inspection
                valids = r["valid_actions"]
                extra = []
                if valids and valids[0]["type"] == "click":
                    from unjev.env.schema import ValidAction

                    vobjs = [ValidAction.from_dict(v) for v in valids]
                    for pi in range(12):
                        extra.append(sample_action_from_valid(rng, vobjs[pi % len(vobjs)]))
                im = render_action_overlay(
                    im,
                    instruction=r["instruction"],
                    pred_action=r["action"],
                    valid_actions=valids,
                    extra_particles=extra,
                )
            tiles.append(im)
        sheet = make_contact_sheet(tiles, cols=cols)
        out_path = prev_dir / name
        sheet.save(out_path, format="PNG")
        saved.append(f"previews/{name}")

    train_sample = _pick_diverse(steps_by_split["train"], 16)
    _save_sheet("train_grid.png", train_sample, cols=4, with_overlay=False)
    _save_sheet("train_overlays.png", train_sample, cols=4, with_overlay=True)

    id_sample = _pick_diverse(steps_by_split["test_holdout"], 12, bucket="in_dist")
    _save_sheet("holdout_in_dist.png", id_sample, cols=4, with_overlay=True)

    vis_sample = _pick_diverse(steps_by_split["test_holdout"], 12, bucket="ood_visual")
    _save_sheet("holdout_ood_visual.png", vis_sample, cols=4, with_overlay=True)

    txt_sample = _pick_diverse(steps_by_split["test_holdout"], 8, bucket="ood_text")
    _save_sheet("holdout_ood_text.png", txt_sample, cols=4, with_overlay=True)

    return saved


def build_dataset(cfg: DatasetBuildConfig) -> dict[str, Any]:
    """Generate the complete MineOS dataset at cfg.root_dir and verify zero-leakage integrity."""
    root = Path(cfg.root_dir)
    for sub in ("episodes", "steps", "images/train", "images/val", "images/test_holdout", "previews", "cache"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    # 1. Write vocabulary metadata files
    vocab_payload = {
        "schema_version": SCHEMA_VERSION,
        "word_vocab_size": WORD_VOCAB_SIZE,
        "word_vocab": list(WORD_VOCAB),
        "core_words": list(CORE_WORDS),
        "ood_words": list(OOD_WORDS),
        "train_themes": list(TRAIN_THEMES),
        "ood_themes": list(OOD_THEMES),
        "train_fonts": list(TRAIN_FONTS),
        "ood_fonts": list(OOD_FONTS),
        "input_labels": list(INPUT_LABELS),
        "checkbox_labels": list(CHECKBOX_LABELS),
        "task_families": list(TASK_FAMILIES),
    }
    vocab_path = root / "vocab.json"
    vocab_path.write_text(json.dumps(vocab_payload, indent=2) + "\n", encoding="utf-8")

    char_vocab_payload = {
        "schema_version": SCHEMA_VERSION,
        "char_vocab_size": CHAR_VOCAB_SIZE,
        "max_text_len": MAX_TEXT_LEN,
        "char_vocab": list(CHAR_VOCAB),
        "action_types": list(ACTION_TYPES),
        "action_dim_char": ACTION_DIM_CHAR,
        "action_dim_vocab": ACTION_DIM_VOCAB,
    }
    char_vocab_path = root / "char_vocab.json"
    char_vocab_path.write_text(json.dumps(char_vocab_payload, indent=2) + "\n", encoding="utf-8")

    # 2. Generate deterministic, collision-free EpisodeSpecs across all 3 splits
    used_signatures: set[str] = set()
    split_plans: dict[str, list[tuple[str, int, tuple[tuple[str, float], ...]]]] = {
        "train": [("in_dist", cfg.train_episodes, DEFAULT_FAMILY_WEIGHTS)],
        "val": [("in_dist", cfg.val_episodes, DEFAULT_FAMILY_WEIGHTS)],
        "test_holdout": [
            ("in_dist", cfg.test_in_dist_episodes, DEFAULT_FAMILY_WEIGHTS),
            ("ood_visual", cfg.test_ood_visual_episodes, DEFAULT_FAMILY_WEIGHTS),
            ("ood_text", cfg.test_ood_text_episodes, OOD_TEXT_FAMILY_WEIGHTS),
        ],
    }

    episodes_by_split: dict[str, list[EpisodeSpec]] = {}
    for split, plan in split_plans.items():
        episodes_by_split[split] = _generate_split_episodes(split, plan, used_signatures)

    # 3. Unroll & render PNGs in parallel
    max_workers = max(1, min(cfg.workers, os.cpu_count() or 1))
    steps_by_split: dict[str, list[dict[str, Any]]] = {}
    split_summaries: dict[str, dict[str, Any]] = {}

    for split in ("train", "val", "test_holdout"):
        eps = episodes_by_split[split]
        extra_modes = cfg.max_extra_modes_train if split == "train" else 0
        tasks = [(ep.to_dict(), str(root), cfg.image_size, extra_modes) for ep in eps]

        if max_workers == 1 or len(tasks) <= 16:
            results = [_rollout_and_render_episode(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(_rollout_and_render_episode, tasks, chunksize=max(1, len(tasks) // (max_workers * 4))))

        ep_dicts: list[dict[str, Any]] = []
        flat_steps: list[dict[str, Any]] = []
        for ep_d, srows in results:
            ep_dicts.append(ep_d)
            flat_steps.extend(srows)

        # Assign deterministic contiguous row_ids
        for rid, srow in enumerate(flat_steps):
            srow["row_id"] = rid

        # Write JSONL files
        ep_jsonl = root / "episodes" / f"{split}.jsonl"
        with ep_jsonl.open("w", encoding="utf-8") as f:
            for ep_d in ep_dicts:
                f.write(json.dumps(ep_d, separators=(",", ":")) + "\n")

        step_jsonl = root / "steps" / f"{split}.jsonl"
        with step_jsonl.open("w", encoding="utf-8") as f:
            for srow in flat_steps:
                f.write(json.dumps(srow, separators=(",", ":")) + "\n")

        steps_by_split[split] = flat_steps

        # Aggregate split statistics
        atype_counts = Counter(r["action"]["type"] for r in flat_steps)
        fam_counts = Counter(e["task_family"] for e in ep_dicts)
        bucket_counts = Counter(e["holdout_bucket"] for e in ep_dicts)
        multimodal_clicks = sum(
            1 for r in flat_steps if (not r["is_alt_mode"]) and r["action"]["type"] == "click" and r["is_multimodal_discrete"]
        )
        unique_clicks = sum(1 for r in flat_steps if (not r["is_alt_mode"]) and r["action"]["type"] == "click")
        split_summaries[split] = {
            "episodes": len(ep_dicts),
            "steps": len(flat_steps),
            "unique_states": sum(1 for r in flat_steps if not r["is_alt_mode"]),
            "alt_mode_steps": sum(1 for r in flat_steps if r["is_alt_mode"]),
            "action_types": dict(sorted(atype_counts.items())),
            "task_families": dict(sorted(fam_counts.items())),
            "holdout_buckets": dict(sorted(bucket_counts.items())),
            "multimodal_click_frac": round(multimodal_clicks / max(1, unique_clicks), 4),
        }

    # 4. Generate preview contact sheets
    preview_files = _build_previews(root, steps_by_split) if cfg.generate_previews else []

    # 5. Compute SHA-256 hashes and write manifest.json
    tracked_files = [
        "vocab.json",
        "char_vocab.json",
        "episodes/train.jsonl",
        "episodes/val.jsonl",
        "episodes/test_holdout.jsonl",
        "steps/train.jsonl",
        "steps/val.jsonl",
        "steps/test_holdout.jsonl",
    ]
    sha_map = {rel: sha256_file(root / rel) for rel in tracked_files}

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "mineos-xs",
        "image_size": cfg.image_size,
        "action_types": list(ACTION_TYPES),
        "action_dim_char": ACTION_DIM_CHAR,
        "action_dim_vocab": ACTION_DIM_VOCAB,
        "char_vocab_size": CHAR_VOCAB_SIZE,
        "max_text_len": MAX_TEXT_LEN,
        "word_vocab_size": WORD_VOCAB_SIZE,
        "seed_namespaces": SPLIT_SEED_BASES,
        "max_extra_modes_train": cfg.max_extra_modes_train,
        "splits": split_summaries,
        "previews": preview_files,
        "sha256": sha_map,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 6. Run strict zero-leakage & integrity check immediately!
    audit = verify_dataset_integrity(root, check_all_images=False)
    manifest["integrity_audit"] = audit
    return manifest
