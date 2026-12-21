"""End-to-end CPU-only builder for data/unjev/md (96k train + 4k horizon-stratified val + 5 holdouts)."""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from unjev.env.renderer import make_contact_sheet
from unjev.md_data.dedup import HoldoutImageBlocklist
from unjev.md_data.hf_adapters import (
    SM_HOLDOUT_SPLITS,
    build_md_aguvis_source,
    build_md_aria_ui_desktop,
    build_md_guiact_multi,
    build_md_guiact_single,
    build_md_os_atlas_desktop,
    mirror_sm_holdouts_960,
)
from unjev.md_data.integrity import verify_md_dataset_integrity
from unjev.md_env.browser_env import generate_md_episode_specs, render_md_episodes_parallel
from unjev.md_env.schema import (
    MD_ACTION_DIM,
    MD_ACTION_TYPES,
    MD_HEIGHT,
    MD_KEY_VOCAB,
    MD_PREV_ACTIONS_LEN,
    MD_SCHEMA_VERSION,
    MD_SEED_BASES,
    MD_TXT_MAX_LEN,
    MD_WIDTH,
)
from unjev.sm_data.integrity import sha256_file
from unjev.sm_env.overlay import render_sm_action_overlay
from unjev.sm_env.schema import SmValidAction
from unjev.vlm.visual101m import SM_MODEL_ID, compute_instruction_span


@dataclass
class MdBuildConfig:
    sm_root: Path = Path("data/unjev/sm")
    md_raw_dir: Path = Path("data/unjev/md/_raw")
    out_root: Path = Path("data/unjev/md")

    # Pillar 1A: Real Multi-Step Web (~32k train, ~1,400 val)
    guiact_multi_train: int = 12000
    guiact_multi_val: int = 500
    aguvis_mind2web_train: int = 7000
    aguvis_mind2web_val: int = 350
    aguvis_guide_train: int = 8000
    aguvis_guide_val: int = 350
    aguvis_miniwob_train: int = 5000
    aguvis_miniwob_val: int = 200

    # Pillar 1B: Real Web + Desktop Grounding (~32k train, ~1,200 val)
    guiact_single_train: int = 14000
    guiact_single_val: int = 450
    os_atlas_train: int = 12000
    os_atlas_val: int = 450
    aria_ui_train: int = 6000
    aria_ui_val: int = 300

    # Pillar 2: Long-Horizon Playwright Chromium Web Apps (~20k train, ~800 val; avg ~9 steps/ep)
    web_train_episodes: int = 2250
    web_val_episodes: int = 90

    # Pillar 3: Disjoint Visual Games & Reflex (~12k train, ~600 val; avg ~10 steps/ep)
    game_train_episodes: int = 1150
    game_val_episodes: int = 60

    browser_workers: int = 12
    mad_threshold: float = 3.0
    include_hf: bool = True
    generate_previews: bool = True
    run_integrity: bool = True


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    atypes = Counter(r["action"]["type"] for r in rows)
    sources = Counter(r["source"] for r in rows)
    horizons = Counter(r["horizon_bucket"] for r in rows)
    unique_imgs = len({r["image_path"] for r in rows})
    unique_instrs = len({r["instruction"] for r in rows})
    n_type = sum(1 for r in rows if r["action"]["type"] == "type")
    n_type_span = sum(1 for r in rows if r["action"]["type"] == "type" and r["action"]["span_start"] > 0)
    n_focus = sum(1 for r in rows if r.get("requires_focus_click", False))
    n_with_prev = sum(1 for r in rows if r.get("prev_actions"))
    return {
        "steps": len(rows),
        "unique_images": unique_imgs,
        "unique_instructions": unique_instrs,
        "action_types": dict(sorted(atypes.items())),
        "sources": dict(sorted(sources.items())),
        "horizon_buckets": dict(sorted(horizons.items())),
        "requires_focus_click_steps": n_focus,
        "steps_with_prev_actions": n_with_prev,
        "type_span_coverage": round(n_type_span / float(max(1, n_type)), 4) if n_type else 1.0,
    }


def _build_md_previews(out_root: Path, rows_by_split: dict[str, list[dict[str, Any]]]) -> list[str]:
    prev_dir = out_root / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def _pick(rows: list[dict[str, Any]], k: int, key_fn) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(str(key_fn(r)), []).append(r)
        keys = sorted(groups.keys())
        out: list[dict[str, Any]] = []
        i = 0
        while len(out) < k and any(groups.values()):
            g = keys[i % len(keys)]
            if groups[g]:
                out.append(groups[g].pop(0))
            i += 1
        return out[:k]

    def _save_grid(name: str, sample: list[dict[str, Any]], cols: int = 3) -> None:
        if not sample:
            return
        tiles: list[Image.Image] = []
        for r in sample:
            with Image.open(out_root / r["image_path"]) as im:
                rgb = im.convert("RGB")
            valids = [SmValidAction.from_dict(v) for v in r["valid_actions"]]
            ov = render_sm_action_overlay(
                rgb,
                instruction=r["instruction"],
                pred_action=r["action"],
                valid_actions=valids,
                output_size=(480, 288),
                title=f"[{r['source']}:{r['task_family']} s={r['step_idx']}/{r['horizon_len']}] {r['instruction']}",
            )
            tiles.append(ov)
        sheet = make_contact_sheet(tiles, cols=cols)
        sheet.save(prev_dir / name, format="PNG")
        saved.append(f"previews/{name}")

    tr = rows_by_split["train"]
    va = rows_by_split["val"]
    _save_grid(
        "pillar1_hf_overlays.png",
        _pick([r for r in tr if not r["source"].startswith("pillar")], 12, lambda r: (r["source"], r["action"]["type"])),
    )
    _save_grid(
        "pillar2_web_overlays.png",
        _pick([r for r in tr if r["source"] == "pillar2_web"], 12, lambda r: (r["task_family"], r["action"]["type"])),
    )
    _save_grid(
        "pillar3_game_overlays.png",
        _pick([r for r in tr if r["source"] == "pillar3_game"], 9, lambda r: (r["task_family"], r["subtype"])),
    )
    _save_grid(
        "val_stratified_overlays.png",
        _pick(va, 12, lambda r: (r["horizon_bucket"], r["source"])),
    )
    return saved


def build_md_dataset(cfg: MdBuildConfig) -> dict[str, Any]:
    """Build `data/unjev/md` cleanly on CPU with holdout-first SHA-256 + dHash/MAD blocking."""
    t_start = time.time()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out_root = Path(cfg.out_root)
    for sub in ("steps", "episodes", "previews", "cache", "images"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    # Symlink images_960x576 -> images for 100% compatibility with existing QKV extraction flags
    sym = out_root / "images_960x576"
    if not sym.exists() and not sym.is_symlink():
        sym.symlink_to("images")

    blocklist = HoldoutImageBlocklist(mad_threshold=cfg.mad_threshold)

    # PHASE 1: Mirror ALL 5 untouched SM holdouts at 960x576 FIRST & populate blocklist!
    print("[md] Phase 1/5: Mirroring 5 untouched SM holdouts at 960x576 & building SHA-256 + dHash/MAD blocklist...", flush=True)
    holdout_rows, forbidden_guiact_ids = mirror_sm_holdouts_960(cfg.sm_root, out_root, blocklist)
    print(f"[md]   Holdouts mirrored ({len(blocklist)} unique holdout images blocked, {len(forbidden_guiact_ids)} GUIAct test IDs blocked).", flush=True)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    # PHASE 2: Pillar 1A & 1B (Permissive Apache-2.0 HF Multi-Step Web + Desktop Grounding)
    if cfg.include_hf:
        guiact_raw = cfg.sm_root / "_raw" / "guiact"
        aguvis_raw = cfg.md_raw_dir / "aguvis"
        osatlas_raw = cfg.md_raw_dir / "os_atlas"
        aria_raw = cfg.md_raw_dir / "aria_ui"

        print("[md] Phase 2/5: Running Pillar 1 HF adapters (960x576, SHA-256 + MAD<3.0 blocked)...", flush=True)
        for label, fn in (
            (
                "guiact_web_multi",
                lambda: build_md_guiact_multi(
                    guiact_raw_dir=guiact_raw,
                    md_root=out_root,
                    blocklist=blocklist,
                    forbidden_image_ids=forbidden_guiact_ids,
                    train_target=cfg.guiact_multi_train,
                    val_target=cfg.guiact_multi_val,
                ),
            ),
            (
                "guiact_web_single",
                lambda: build_md_guiact_single(
                    guiact_raw_dir=guiact_raw,
                    md_root=out_root,
                    blocklist=blocklist,
                    forbidden_image_ids=forbidden_guiact_ids,
                    train_target=cfg.guiact_single_train,
                    val_target=cfg.guiact_single_val,
                ),
            ),
            (
                "aguvis_mind2web",
                lambda: build_md_aguvis_source(
                    source_name="aguvis_mind2web",
                    json_path=aguvis_raw / "mind2web-l1.json",
                    zip_path=aguvis_raw / "mind2web.zip",
                    md_root=out_root,
                    blocklist=blocklist,
                    span_computer=compute_instruction_span,
                    train_target=cfg.aguvis_mind2web_train,
                    val_target=cfg.aguvis_mind2web_val,
                ),
            ),
            (
                "aguvis_guide",
                lambda: build_md_aguvis_source(
                    source_name="aguvis_guide",
                    json_path=aguvis_raw / "guide.json",
                    zip_path=aguvis_raw / "guide.zip",
                    md_root=out_root,
                    blocklist=blocklist,
                    span_computer=compute_instruction_span,
                    train_target=cfg.aguvis_guide_train,
                    val_target=cfg.aguvis_guide_val,
                ),
            ),
            (
                "aguvis_miniwob",
                lambda: build_md_aguvis_source(
                    source_name="aguvis_miniwob",
                    json_path=aguvis_raw / "miniwob-l1.json",
                    zip_path=aguvis_raw / "miniwob.zip",
                    md_root=out_root,
                    blocklist=blocklist,
                    span_computer=compute_instruction_span,
                    train_target=cfg.aguvis_miniwob_train,
                    val_target=cfg.aguvis_miniwob_val,
                ),
            ),
            (
                "os_atlas_desktop",
                lambda: build_md_os_atlas_desktop(
                    os_atlas_dir=osatlas_raw,
                    md_root=out_root,
                    blocklist=blocklist,
                    train_target=cfg.os_atlas_train,
                    val_target=cfg.os_atlas_val,
                ),
            ),
            (
                "aria_ui_ubuntu",
                lambda: build_md_aria_ui_desktop(
                    aria_dir=aria_raw,
                    md_root=out_root,
                    blocklist=blocklist,
                    train_target=cfg.aria_ui_train,
                    val_target=cfg.aria_ui_val,
                ),
            ),
        ):
            t0 = time.time()
            tr_part, va_part = fn()
            train_rows.extend(tr_part)
            val_rows.extend(va_part)
            print(f"[md]   {label:20s}: train={len(tr_part):6d}, val={len(va_part):4d} ({time.time() - t0:.1f}s)", flush=True)

    # PHASE 3: Pillars 2 & 3 (Playwright Chromium 960x576 Long-Horizon Web Apps + Disjoint Games)
    print(
        f"[md] Phase 3/5: Rendering Pillars 2 & 3 Playwright 960x576 episodes "
        f"(train={cfg.web_train_episodes}w+{cfg.game_train_episodes}g, val={cfg.web_val_episodes}w+{cfg.game_val_episodes}g, workers={cfg.browser_workers})...",
        flush=True,
    )
    t0 = time.time()
    tr_specs = generate_md_episode_specs(
        split="train",
        n_web_episodes=cfg.web_train_episodes,
        n_game_episodes=cfg.game_train_episodes,
    )
    va_specs = generate_md_episode_specs(
        split="val",
        n_web_episodes=cfg.web_val_episodes,
        n_game_episodes=cfg.game_val_episodes,
    )
    tr_pw = render_md_episodes_parallel(tr_specs, out_root, num_workers=cfg.browser_workers)
    va_pw = render_md_episodes_parallel(va_specs, out_root, num_workers=min(cfg.browser_workers, 6))
    train_rows.extend(tr_pw)
    val_rows.extend(va_pw)
    print(f"[md]   Playwright Pillars 2+3: train={len(tr_pw):6d}, val={len(va_pw):4d} ({time.time() - t0:.1f}s)", flush=True)

    # PHASE 4: Filter any Playwright episodes matching holdout blocklist (e.g. accidental symmetric dHash),
    # guarantee zero train/val image-hash collision, deterministic shuffle of train, assign row_id 0..N-1, write JSONLs
    print("[md] Phase 4/5: Writing JSONLs, previews, and manifest...", flush=True)
    from concurrent.futures import ThreadPoolExecutor

    def _filter_pw_against_blocklist(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pw_paths = sorted({str(r["image_path"]) for r in rows if str(r["source"]).startswith("pillar")})
        if not pw_paths:
            return rows
        bad_paths: set[str] = set()

        def _chk_p(rel: str) -> tuple[str, bool]:
            with Image.open(out_root / rel) as im:
                blocked, _, _, _ = blocklist.check_image(im)
            return rel, blocked

        with ThreadPoolExecutor(max_workers=16) as ex:
            for rel, blocked in ex.map(_chk_p, pw_paths):
                if blocked:
                    bad_paths.add(rel)
        if not bad_paths:
            return rows
        bad_eps = {str(r["episode_id"]) for r in rows if str(r["image_path"]) in bad_paths}
        print(f"[md]   Filtered {len(bad_eps)} Playwright episodes hitting holdout dHash/MAD guard.", flush=True)
        return [r for r in rows if str(r["episode_id"]) not in bad_eps]

    train_rows = _filter_pw_against_blocklist(train_rows)
    val_rows = _filter_pw_against_blocklist(val_rows)

    train_hashes = {str(r["image_hash"]) for r in train_rows}
    bad_val_eps = {str(r["episode_id"]) for r in val_rows if str(r["image_hash"]) in train_hashes}
    if bad_val_eps:
        val_rows = [r for r in val_rows if str(r["episode_id"]) not in bad_val_eps]
        print(f"[md]   Dropped {len(bad_val_eps)} val episodes sharing duplicate upstream image_hash with train.", flush=True)

    rng = random.Random(20261213)
    rng.shuffle(train_rows)

    rows_by_split: dict[str, list[dict[str, Any]]] = {
        "train": train_rows,
        "val": val_rows,
        **holdout_rows,
    }

    sha_map: dict[str, str] = {}
    split_summaries: dict[str, Any] = {}
    for sp, rows in rows_by_split.items():
        for i, r in enumerate(rows):
            r["row_id"] = i
        out_jsonl = out_root / "steps" / f"{sp}.jsonl"
        _write_jsonl(out_jsonl, rows)
        sha_map[f"steps/{sp}.jsonl"] = sha256_file(out_jsonl)
        split_summaries[sp] = _summarize_split(rows)

    previews = _build_md_previews(out_root, rows_by_split) if cfg.generate_previews else []

    # PHASE 5: Full Independent Integrity & Zero-Leakage Audit
    audit: dict[str, Any] | None = None
    if cfg.run_integrity:
        print("[md] Phase 5/5: Running SHA-256 + perceptual dHash/MAD(<3.0) integrity audit...", flush=True)
        audit = verify_md_dataset_integrity(out_root, mad_threshold=cfg.mad_threshold)
        if not audit["passed"]:
            raise RuntimeError(f"data/unjev/md integrity audit FAILED: {audit['errors']}")
        print(
            f"[md]   INTEGRITY PASS! checked {audit['checked_train_val_unique_images']} train/val unique imgs vs "
            f"{audit['holdout_unique_images']} holdout imgs (0 SHA / 0 dHash / 0 MAD<{cfg.mad_threshold} collisions).",
            flush=True,
        )

    manifest = {
        "schema_version": MD_SCHEMA_VERSION,
        "dataset_name": "unjev-md",
        "width": MD_WIDTH,
        "height": MD_HEIGHT,
        "action_types": list(MD_ACTION_TYPES),
        "key_vocab": list(MD_KEY_VOCAB),
        "txt_max_len": MD_TXT_MAX_LEN,
        "action_dim": MD_ACTION_DIM,
        "prev_actions_len": MD_PREV_ACTIONS_LEN,
        "span_tokenizer_model_id": SM_MODEL_ID,
        "seed_namespaces": dict(MD_SEED_BASES),
        "sources_and_licenses": {
            "yiye2023/GUIAct": "apache-2.0",
            "xlangai/aguvis-stage2 (mind2web, guide, miniwob)": "apache-2.0",
            "OS-Copilot/OS-Atlas-data (desktop linux, macos)": "apache-2.0",
            "Aria-UI/Aria-UI_Data (desktop ubuntu batch2)": "apache-2.0",
            "unjev/md_env (Playwright 960x576 web + disjoint games)": "apache-2.0",
            "Writer/omniact (test holdout only)": "mit",
            "OS-Copilot/ScreenSpot-v2 (external zero-shot holdout only)": "apache-2.0",
            "ServiceNow/ui-vision (external zero-shot holdout only)": "mit",
        },
        "splits": split_summaries,
        "previews": previews,
        "integrity_audit": audit,
        "sha256": sha_map,
        "build_elapsed_sec": round(time.time() - t_start, 1),
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[md] DONE in {manifest['build_elapsed_sec']}s -> {out_root / 'manifest.json'}", flush=True)
    return manifest


__all__ = ["MdBuildConfig", "build_md_dataset"]
