"""Independent integrity & zero-leakage verifier for data/unjev/md (enforces all #242 guards)."""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from unjev.md_data.dedup import HoldoutImageBlocklist, compute_image_fingerprints
from unjev.md_data.hf_adapters import SM_HOLDOUT_SPLITS
from unjev.md_env.schema import MD_HEIGHT, MD_PREV_ACTIONS_LEN, MD_WIDTH, horizon_bucket

_FORBIDDEN_TASK_RE = re.compile(
    r"(?<![a-z])(minesweeper|solitaire|klondike|freecell|spider[\s_-]*solitaire|chess|dino[\s_-]*runner|northstar[\s_-]*home)(?![a-z])",
    re.IGNORECASE,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def verify_md_dataset_integrity(
    md_root: Path | str,
    *,
    train_split: str = "train",
    val_split: str = "val",
    mad_threshold: float = 3.0,
    check_all_image_dims: bool = True,
) -> dict[str, Any]:
    """Run exhaustive zero-leakage (SHA-256 + dHash + 16x16 MAD < 3.0) & schema audit on data/unjev/md."""
    root = Path(md_root)
    steps_dir = root / "steps"
    errors: list[str] = []

    splits: dict[str, list[dict[str, Any]]] = {}
    for sp in (train_split, val_split, *SM_HOLDOUT_SPLITS):
        p = steps_dir / f"{sp}.jsonl"
        if not p.is_file():
            errors.append(f"Missing split file: {p}")
            splits[sp] = []
        else:
            splits[sp] = _load_jsonl(p)

    # 1. Build holdout blocklist (SHA-256 + dHash + 16x16 grayscale MAD < 3.0) from ALL 5 holdouts in parallel
    blocklist = HoldoutImageBlocklist(mad_threshold=mad_threshold)
    holdout_img_paths: set[str] = set()
    for sp in SM_HOLDOUT_SPLITS:
        for r in splits[sp]:
            holdout_img_paths.add(str(r["image_path"]))

    def _fp_path(rel: str) -> tuple[str, bool, bool, tuple[str, int, Any] | None]:
        p = root / rel
        if not p.is_file():
            return (rel, False, True, None)
        with Image.open(p) as im:
            dim_ok = (not check_all_image_dims) or (im.size == (MD_WIDTH, MD_HEIGHT))
            fp = compute_image_fingerprints(im)
        return (rel, True, dim_ok, fp)

    with ThreadPoolExecutor(max_workers=16) as ex:
        for rel, exists, dim_ok, fp in ex.map(_fp_path, sorted(holdout_img_paths)):
            if not exists:
                errors.append(f"Missing holdout image: {root / rel}")
                continue
            if not dim_ok:
                errors.append(f"Holdout image wrong size: {rel}")
            if fp is not None:
                sha, dh, t16 = fp
                if sha not in blocklist.sha_set:
                    blocklist.sha_set.add(sha)
                    blocklist.dhash_set.add(dh)
                    blocklist._thumbs_list.append(t16)
    blocklist.finalize()

    # 2. Audit train & val: zero holdout collision (SHA + dHash + MAD < 3.0), zero episode overlap,
    #    100% span-valid TYPE, zero unfocused GUIAct/Mind2Web TYPE, exact prev_actions & horizon consistency!
    train_eps = {str(r["episode_id"]) for r in splits[train_split]}
    val_eps = {str(r["episode_id"]) for r in splits[val_split]}
    ep_overlap = train_eps & val_eps
    if ep_overlap:
        errors.append(f"Train/Val episode overlap: {len(ep_overlap)} (e.g. {list(ep_overlap)[:3]})")

    train_hashes = {str(r["image_hash"]) for r in splits[train_split]}
    val_hashes = {str(r["image_hash"]) for r in splits[val_split]}
    tv_hash_overlap = train_hashes & val_hashes
    if tv_hash_overlap:
        errors.append(f"Train/Val image_hash overlap: {len(tv_hash_overlap)}")

    mad_collisions = 0
    sha_collisions = 0
    bad_type_spans = 0
    unfocused_hf_types = 0
    bad_prev_actions = 0
    bad_horizons = 0
    forbidden_arena_rows = 0
    missing_imgs = 0
    wrong_dim_imgs = 0

    checked_img_paths: set[str] = {str(r["image_path"]) for sp in (train_split, val_split) for r in splits[sp]}

    def _audit_img(rel: str) -> tuple[bool, bool, str]:
        p = root / rel
        if not p.is_file():
            return (False, True, "")
        with Image.open(p) as im:
            dim_ok = (not check_all_image_dims) or (im.size == (MD_WIDTH, MD_HEIGHT))
            blocked, reason, _, _ = blocklist.check_image(im)
        return (True, dim_ok, reason if blocked else "")

    with ThreadPoolExecutor(max_workers=16) as ex:
        for exists, dim_ok, block_reason in ex.map(_audit_img, sorted(checked_img_paths)):
            if not exists:
                missing_imgs += 1
            else:
                if not dim_ok:
                    wrong_dim_imgs += 1
                if block_reason == "sha256":
                    sha_collisions += 1
                elif block_reason:
                    mad_collisions += 1

    for sp in (train_split, val_split):
        for r in splits[sp]:
            act = r["action"]
            atype = str(act["type"])
            src = str(r["source"])
            if atype == "type":
                s0, s1 = int(act.get("span_start", 0)), int(act.get("span_end", 0))
                if s0 <= 0 or s1 < s0:
                    bad_type_spans += 1
                if src in ("guiact_web_multi", "guiact_web_single", "aguvis_mind2web"):
                    unfocused_hf_types += 1

            s_idx = int(r["step_idx"])
            h_len = int(r["horizon_len"])
            hb = str(r["horizon_bucket"])
            pa = r.get("prev_actions")
            if not isinstance(pa, list) or len(pa) > MD_PREV_ACTIONS_LEN:
                bad_prev_actions += 1
            elif (s_idx == 0 or h_len == 1) and len(pa) != 0:
                bad_prev_actions += 1
            if h_len < 1 or hb != horizon_bucket(h_len):
                bad_horizons += 1

            if _FORBIDDEN_TASK_RE.search(str(r.get("task_family", ""))) or _FORBIDDEN_TASK_RE.search(
                str(r.get("instruction", ""))
            ):
                forbidden_arena_rows += 1

    for lbl, val in (
        ("holdout_sha_collisions", sha_collisions),
        ("holdout_dhash_or_mad_collisions", mad_collisions),
        ("bad_type_spans", bad_type_spans),
        ("unfocused_hf_types", unfocused_hf_types),
        ("bad_prev_actions", bad_prev_actions),
        ("bad_horizons", bad_horizons),
        ("forbidden_arena_rows", forbidden_arena_rows),
        ("missing_imgs", missing_imgs),
        ("wrong_dim_imgs", wrong_dim_imgs),
    ):
        if val > 0:
            errors.append(f"{lbl}={val}")

    summary = {
        "passed": len(errors) == 0,
        "errors": errors,
        "holdout_unique_images": len(blocklist),
        "checked_train_val_unique_images": len(checked_img_paths),
        "counts": {sp: len(rows) for sp, rows in splits.items()},
        "train_split": train_split,
        "val_split": val_split,
        "train_horizon_buckets": dict(Counter(r["horizon_bucket"] for r in splits[train_split])),
        "val_horizon_buckets": dict(Counter(r["horizon_bucket"] for r in splits[val_split])),
        "train_action_types": dict(Counter(r["action"]["type"] for r in splits[train_split])),
        "val_action_types": dict(Counter(r["action"]["type"] for r in splits[val_split])),
        "train_sources": dict(Counter(r["source"] for r in splits[train_split])),
        "val_sources": dict(Counter(r["source"] for r in splits[val_split])),
        "checks": {
            "holdout_sha_collisions": sha_collisions,
            "holdout_dhash_or_mad_collisions": mad_collisions,
            "train_val_episode_overlap": len(ep_overlap),
            "train_val_hash_overlap": len(tv_hash_overlap),
            "bad_type_spans": bad_type_spans,
            "unfocused_hf_types": unfocused_hf_types,
            "bad_prev_actions": bad_prev_actions,
            "bad_horizons": bad_horizons,
            "forbidden_arena_rows": forbidden_arena_rows,
            "missing_imgs": missing_imgs,
            "wrong_dim_imgs": wrong_dim_imgs,
        },
    }
    return summary


__all__ = ["verify_md_dataset_integrity"]
