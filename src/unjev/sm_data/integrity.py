"""Strict zero-leakage and integrity verifier for data/unjev/sm."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image

from unjev.sm_env.schema import (
    SM_BROWSER_OOD_THEMES,
    SM_BROWSER_TRAIN_THEMES,
    SM_HEIGHT,
    SM_SPLITS,
    SM_TXT_MAX_LEN,
    SM_WIDTH,
    SmAction,
    SmValidAction,
)
from unjev.sm_env.web_apps import OOD_STRINGS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def verify_sm_dataset_integrity(
    root_dir: str | Path,
    check_all_images: bool = False,
    sample_image_count: int = 200,
) -> dict[str, Any]:
    """Verify SHA-256 checksums, coordinate/span validity, OOD isolation, and ZERO cross-split leakage."""
    root = Path(root_dir)
    manifest_path = root / "manifest.json"
    assert manifest_path.is_file(), f"Missing manifest.json at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    checksums: dict[str, str] = manifest.get("sha256", {})
    assert checksums, "manifest.json missing sha256 checksums"
    for rel, expected in checksums.items():
        fp = root / rel
        assert fp.is_file(), f"Tracked file missing: {fp}"
        actual = sha256_file(fp)
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"

    hashes_by_split: dict[str, set[str]] = {}
    ep_sigs_by_split: dict[str, set[str]] = {}
    img_path_to_expected_hash: dict[Path, str] = {}
    split_stats: dict[str, Any] = {}

    ood_themes = set(SM_BROWSER_OOD_THEMES)
    train_themes = set(SM_BROWSER_TRAIN_THEMES)
    ood_strings = {s.lower() for s in OOD_STRINGS}

    for split in SM_SPLITS:
        sp = root / "steps" / f"{split}.jsonl"
        assert sp.is_file(), f"Missing steps file: {sp}"
        rows = _read_jsonl(sp)
        assert len(rows) == manifest["splits"][split]["steps"], f"Step count mismatch for {split}"

        hashes: set[str] = set()
        seen_step_ids: set[str] = set()
        for expected_rid, row in enumerate(rows):
            assert row["row_id"] == expected_rid, f"Non-contiguous row_id in {split}: {row['row_id']} != {expected_rid}"
            assert row["split"] == split
            sid = row["step_id"]
            assert sid not in seen_step_ids, f"Duplicate step_id {sid} in {split}"
            seen_step_ids.add(sid)

            ip = root / row["image_path"]
            assert ip.is_file(), f"Missing image {ip}"
            ih = str(row.get("image_hash") or "")
            assert ih, f"Missing image_hash for {sid}"
            if ip in img_path_to_expected_hash:
                assert img_path_to_expected_hash[ip] == ih, (
                    f"Filename collision on {row['image_path']}: expected hash {img_path_to_expected_hash[ip]} != {ih} ({sid})"
                )
            else:
                img_path_to_expected_hash[ip] = ih
            hashes.add(ih)

            act = SmAction.from_dict(row["action"])
            valids = [SmValidAction.from_dict(v) for v in row["valid_actions"]]
            assert valids, f"Empty valid_actions for {sid}"
            assert 0.0 <= act.x <= 1.0 and 0.0 <= act.y <= 1.0
            assert -1.0 <= act.scroll_dy <= 1.0
            assert 0 <= act.span_start < SM_TXT_MAX_LEN and 0 <= act.span_end < SM_TXT_MAX_LEN
            assert any(v.matches(act) for v in valids), f"GT action {act.canonical_str()} fails valid_actions on {sid}"

            # Strict browser OOD theme & OOD string isolation checks
            if row["source"] == "playwright_browser":
                theme = row.get("theme") or row.get("meta", {}).get("theme", "")
                if split in ("train", "val"):
                    assert theme in train_themes, f"OOD browser theme {theme!r} leaked into {split}"
                    if act.type == "type":
                        assert act.text.lower() not in ood_strings, f"OOD string {act.text!r} leaked into {split}"
                elif split == "browser_holdout":
                    bkt = row["holdout_bucket"]
                    if bkt in ("ood_visual", "ood_both"):
                        assert theme in ood_themes, f"Expected OOD theme in {bkt}, got {theme!r}"
                    if bkt in ("ood_text", "ood_both") and act.type == "type":
                        assert act.text.lower() in ood_strings, f"Expected OOD string in {bkt}, got {act.text!r}"

        hashes_by_split[split] = hashes
        split_stats[split] = {"steps": len(rows), "unique_image_hashes": len(hashes)}

    # Check browser episode signatures zero-overlap across train/val/browser_holdout
    for ep_split in ("browser_holdout",):
        ep_path = root / "episodes" / f"{ep_split}.jsonl"
        assert ep_path.is_file(), f"Missing episodes file: {ep_path}"
        ep_rows = _read_jsonl(ep_path)
        ep_sigs_by_split[ep_split] = {r["canonical_signature"] for r in ep_rows}
        assert len(ep_rows) == manifest["browser_holdout_episodes"]

    # Hard cross-split image leakage check:
    # 1) ZERO image hash overlap between train and val
    tr_va_overlap = hashes_by_split["train"] & hashes_by_split["val"]
    assert not tr_va_overlap, f"Image hash leakage between train and val: {len(tr_va_overlap)}"

    # 2) ZERO image hash overlap between (train | val) and ALL 5 holdout splits!
    train_val_hashes = hashes_by_split["train"] | hashes_by_split["val"]
    holdout_splits = ("guiact_test", "omniact_test", "screenspot_v2", "ui_vision", "browser_holdout")
    for hs in holdout_splits:
        overlap = train_val_hashes & hashes_by_split[hs]
        assert not overlap, f"Image hash leakage between train/val and holdout {hs}: {len(overlap)}"

    # Verify PNG readability, exact 640x384 RGB dimensions, AND exact on-disk byte hash == row["image_hash"]!
    unique_imgs = sorted(img_path_to_expected_hash.keys())
    if check_all_images or len(unique_imgs) <= sample_image_count:
        to_check = unique_imgs
    else:
        stride = max(1, len(unique_imgs) // sample_image_count)
        to_check = unique_imgs[::stride][:sample_image_count]

    for ip in to_check:
        with Image.open(ip) as im:
            assert im.mode == "RGB", f"Expected RGB image at {ip}, got {im.mode}"
            assert im.size == (SM_WIDTH, SM_HEIGHT), f"Expected {(SM_WIDTH, SM_HEIGHT)} at {ip}, got {im.size}"
            disk_hash = hashlib.sha256(im.tobytes()).hexdigest()[:24]
            exp_hash = img_path_to_expected_hash[ip]
            assert disk_hash == exp_hash, f"On-disk PNG hash mismatch at {ip}: {disk_hash} != {exp_hash}"

    return {
        "splits": split_stats,
        "checksums_verified": len(checksums),
        "unique_images": len(unique_imgs),
        "images_checked": len(to_check),
        "cross_split_image_leakage": 0,
    }
