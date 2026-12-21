"""Strict zero-leakage and integrity verification for MineOS datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image

from unjev.env.schema import (
    Action,
    OOD_FONTS,
    OOD_THEMES,
    OOD_WORDS,
    TRAIN_FONTS,
    TRAIN_THEMES,
    ValidAction,
    sanitize_text,
)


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


def verify_dataset_integrity(
    root_dir: str | Path,
    check_all_images: bool = False,
    sample_image_count: int = 128,
) -> dict[str, Any]:
    """Run exhaustive integrity, schema, and strict zero-leakage assertions on a generated dataset.

    Raises AssertionError if any invariant is violated. Returns a structured audit summary dict.
    """
    root = Path(root_dir)
    manifest_path = root / "manifest.json"
    assert manifest_path.is_file(), f"Missing manifest.json at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify SHA-256 checksums for all tracked files
    checksums: dict[str, str] = manifest.get("sha256", {})
    assert checksums, "manifest.json missing sha256 section"
    for rel_path, expected_hash in checksums.items():
        fp = root / rel_path
        assert fp.is_file(), f"Tracked file missing: {fp}"
        actual_hash = sha256_file(fp)
        assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel_path}: {actual_hash} != {expected_hash}"

    image_size = int(manifest["image_size"])
    splits = ("train", "val", "test_holdout")

    ep_ids_by_split: dict[str, set[str]] = {}
    sigs_by_split: dict[str, set[str]] = {}
    label_word_pairs: dict[str, set[tuple[str, str]]] = {s: set() for s in splits}
    all_image_paths: list[Path] = []
    stats: dict[str, Any] = {"splits": {}, "checksums_verified": len(checksums)}

    ood_words_set = set(OOD_WORDS)
    ood_themes_set = set(OOD_THEMES)
    ood_fonts_set = set(OOD_FONTS)
    train_themes_set = set(TRAIN_THEMES)
    train_fonts_set = set(TRAIN_FONTS)

    for split in splits:
        ep_rows = _read_jsonl(root / "episodes" / f"{split}.jsonl")
        step_rows = _read_jsonl(root / "steps" / f"{split}.jsonl")
        assert len(ep_rows) == manifest["splits"][split]["episodes"], f"{split} episode count mismatch"
        assert len(step_rows) == manifest["splits"][split]["steps"], f"{split} step count mismatch"

        ep_ids = set()
        sigs = set()
        ep_bucket_map: dict[str, str] = {}

        for ep in ep_rows:
            eid = ep["episode_id"]
            assert eid not in ep_ids, f"Duplicate episode_id {eid} in {split}"
            ep_ids.add(eid)
            assert ep["split"] == split
            bucket = ep["holdout_bucket"]
            ep_bucket_map[eid] = bucket
            sigs.add(ep["canonical_signature"])

            st = ep["initial_state"]
            goal = ep["goal"]
            theme = st["theme"]
            font = st["font"]

            # Theme & font leakage assertions
            if split in ("train", "val"):
                assert theme in train_themes_set, f"OOD theme {theme!r} leaked into {split}"
                assert font in train_fonts_set, f"OOD font {font!r} leaked into {split}"
            elif bucket == "ood_visual":
                assert theme in ood_themes_set, f"Expected OOD theme in ood_visual, got {theme!r}"
                assert font in ood_fonts_set, f"Expected OOD font in ood_visual, got {font!r}"
            else:
                assert theme in train_themes_set, f"Unexpected theme {theme!r} in bucket {bucket}"
                assert font in train_fonts_set, f"Unexpected font {font!r} in bucket {bucket}"

            # Word & compositional (label, word) leakage assertions
            target_text = sanitize_text(goal.get("target_text", ""))
            if target_text:
                if split in ("train", "val"):
                    assert target_text not in ood_words_set, f"OOD word {target_text!r} leaked into {split}"
                elif bucket == "ood_text":
                    assert target_text in ood_words_set, f"Non-OOD word {target_text!r} in ood_text"
                else:
                    assert target_text not in ood_words_set, f"OOD word {target_text!r} in bucket {bucket}"

                # Record (field_label, word) pair for non-ood_text compositional split check
                if bucket != "ood_text":
                    target_id = goal.get("target_input_id", "")
                    lbl = ""
                    for w in st.get("widgets", []):
                        if w["id"] == target_id:
                            lbl = w["label"]
                            break
                    if lbl:
                        label_word_pairs[split].add((lbl, target_text))

        ep_ids_by_split[split] = ep_ids
        sigs_by_split[split] = sigs

        # Verify steps belong to split, have contiguous row_id, valid image files, and match valid_actions
        seen_step_ids: set[str] = set()
        for expected_row_id, row in enumerate(step_rows):
            assert row["row_id"] == expected_row_id, f"Non-contiguous row_id in {split}: {row['row_id']} != {expected_row_id}"
            assert row["split"] == split
            eid = row["episode_id"]
            assert eid in ep_ids, f"Step {row['step_id']} references unknown episode {eid} in {split}"
            assert row["holdout_bucket"] == ep_bucket_map[eid]
            assert row["step_id"] not in seen_step_ids, f"Duplicate step_id {row['step_id']}"
            seen_step_ids.add(row["step_id"])

            img_path = root / row["image_path"]
            assert img_path.is_file(), f"Missing image {img_path}"
            all_image_paths.append(img_path)

            act = Action.from_dict(row["action"])
            valids = [ValidAction.from_dict(v) for v in row["valid_actions"]]
            assert valids, f"Empty valid_actions for {row['step_id']}"
            assert any(v.matches(act) for v in valids), (
                f"Ground-truth action {act.canonical_str()} does not match any valid_action in {row['step_id']}"
            )

        stats["splits"][split] = {
            "episodes": len(ep_rows),
            "steps": len(step_rows),
            "unique_signatures": len(sigs),
        }

    # 2. Cross-split zero-leakage assertions
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            ep_overlap = ep_ids_by_split[s1] & ep_ids_by_split[s2]
            assert not ep_overlap, f"Episode ID overlap between {s1} and {s2}: {len(ep_overlap)}"
            sig_overlap = sigs_by_split[s1] & sigs_by_split[s2]
            assert not sig_overlap, f"Canonical signature leakage between {s1} and {s2}: {len(sig_overlap)}"
            pair_overlap = label_word_pairs[s1] & label_word_pairs[s2]
            assert not pair_overlap, f"(label, word) compositional leakage between {s1} and {s2}: {list(pair_overlap)[:5]}"

    # 3. Verify PNG integrity & exact dimensions
    unique_images = sorted(set(all_image_paths))
    if check_all_images or len(unique_images) <= sample_image_count:
        to_check = unique_images
    else:
        stride = max(1, len(unique_images) // sample_image_count)
        to_check = unique_images[::stride][:sample_image_count]

    for ip in to_check:
        with Image.open(ip) as im:
            assert im.mode == "RGB", f"Expected RGB image at {ip}, got {im.mode}"
            assert im.size == (image_size, image_size), f"Expected {(image_size, image_size)} at {ip}, got {im.size}"

    stats["unique_images"] = len(unique_images)
    stats["images_checked"] = len(to_check)
    stats["cross_split_leakage"] = 0
    return stats
