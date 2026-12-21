"""End-to-end builder for data/unjev/sm (100% Apache-2.0/MIT HF stack + Playwright Chromium)."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from unjev.env.renderer import make_contact_sheet
from unjev.sm_data.browser_gen import (
    BROWSER_FAMILY_WEIGHTS,
    BROWSER_OOD_TEXT_WEIGHTS,
    BROWSER_SPLIT_SEED_BASES,
    generate_browser_episode_specs,
    render_browser_episodes_parallel,
)
from unjev.sm_data.hf_adapters import (
    build_guiact_from_json_and_parquet,
    build_omniact_split,
    build_screenspot_v2,
    build_ui_vision,
)
from unjev.sm_data.integrity import sha256_file, verify_sm_dataset_integrity
from unjev.sm_env.overlay import render_sm_action_overlay
from unjev.sm_env.schema import (
    SM_ACTION_DIM,
    SM_ACTION_TYPES,
    SM_HEIGHT,
    SM_KEY_VOCAB,
    SM_SCHEMA_VERSION,
    SM_SPLITS,
    SM_TXT_MAX_LEN,
    SM_WIDTH,
    SmValidAction,
)
from unjev.sm_env.browser_env import sample_sm_action_from_valid
from unjev.vlm.visual101m import SM_MODEL_ID, compute_instruction_span


@dataclass
class SmBuildConfig:
    raw_dir: Path = Path("data/unjev/sm/_raw")
    out_root: Path = Path("data/unjev/sm")
    # GUIAct train quotas (~18k balanced English real-web steps)
    guiact_single_train_quotas: dict[str, int] | None = None
    guiact_multi_train_quotas: dict[str, int] | None = None
    guiact_val_target: int = 1200
    # OmniAct quotas
    omniact_train_max: int = 3500
    omniact_val_max: int = 500
    omniact_test_max: int | None = None
    # Playwright Chromium episodes
    browser_train_episodes: int = 1600
    browser_val_episodes: int = 150
    browser_holdout_in_dist: int = 80
    browser_holdout_ood_visual: int = 80
    browser_holdout_ood_both: int = 40
    browser_max_extra_modes_train: int = 2
    browser_workers: int = 8
    # External holdouts (None = ALL rows)
    screenspot_max: int | None = None
    ui_vision_max: int | None = None
    include_hf: bool = True
    generate_previews: bool = True

    def __post_init__(self) -> None:
        if self.guiact_single_train_quotas is None:
            self.guiact_single_train_quotas = {"click": 9500, "type": 3600, "scroll": 2200, "done": 1000}
        if self.guiact_multi_train_quotas is None:
            self.guiact_multi_train_quotas = {"click": 1800, "type": 400, "scroll": 400, "done": 200}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    atypes = Counter(r["action"]["type"] for r in rows)
    sources = Counter(r["source"] for r in rows)
    buckets = Counter(r["holdout_bucket"] for r in rows)
    unique_imgs = len({r["image_path"] for r in rows})
    n_type = sum(1 for r in rows if r["action"]["type"] == "type")
    n_type_span = sum(1 for r in rows if r["action"]["type"] == "type" and r["action"]["span_start"] > 0)
    return {
        "steps": len(rows),
        "unique_images": unique_imgs,
        "alt_mode_steps": sum(1 for r in rows if r.get("is_alt_mode", False)),
        "action_types": dict(sorted(atypes.items())),
        "sources": dict(sorted(sources.items())),
        "holdout_buckets": dict(sorted(buckets.items())),
        "type_span_coverage": round(n_type_span / float(max(1, n_type)), 4) if n_type else 1.0,
    }


def _build_sm_previews(out_root: Path, rows_by_split: dict[str, list[dict[str, Any]]]) -> list[str]:
    prev_dir = out_root / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def _save_grid(name: str, rows: list[dict[str, Any]], cols: int = 3, with_overlay: bool = True) -> None:
        if not rows:
            return
        rng = random.Random(42)
        tiles: list[Image.Image] = []
        for r in rows:
            im = Image.open(out_root / r["image_path"]).convert("RGB")
            if with_overlay:
                valids = [SmValidAction.from_dict(v) for v in r["valid_actions"]]
                extra = []
                if valids and valids[0].type == "click":
                    for k in range(10):
                        extra.append(sample_sm_action_from_valid(rng, valids[k % len(valids)]))
                im = render_sm_action_overlay(
                    im,
                    instruction=r["instruction"],
                    pred_action=r["action"],
                    valid_actions=valids,
                    extra_particles=extra,
                    output_size=(480, 288),
                    title=f"[{r['source']}] {r['instruction']}",
                )
            else:
                im = im.resize((480, 288), resample=Image.Resampling.LANCZOS)
            tiles.append(im)
        sheet = make_contact_sheet(tiles, cols=cols)
        sheet.save(prev_dir / name, format="PNG")
        saved.append(f"previews/{name}")

    def _pick_balanced(rows: list[dict[str, Any]], k: int, key_fn) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            if r.get("is_alt_mode", False):
                continue
            groups.setdefault(str(key_fn(r)), []).append(r)
        keys = sorted(groups.keys())
        out: list[dict[str, Any]] = []
        idx = 0
        while len(out) < k and any(groups.values()):
            g = keys[idx % len(keys)]
            if groups[g]:
                out.append(groups[g].pop(0))
            idx += 1
        return out[:k]

    _save_grid("train_mixed_overlays.png", _pick_balanced(rows_by_split["train"], 12, lambda r: (r["source"], r["action"]["type"])), cols=3)
    _save_grid("browser_holdout_overlays.png", _pick_balanced(rows_by_split["browser_holdout"], 12, lambda r: (r["holdout_bucket"], r["task_family"])), cols=3)
    if rows_by_split["guiact_test"]:
        _save_grid("guiact_test_overlays.png", _pick_balanced(rows_by_split["guiact_test"], 9, lambda r: r["action"]["type"]), cols=3)
    if rows_by_split["screenspot_v2"]:
        _save_grid("screenspot_v2_overlays.png", _pick_balanced(rows_by_split["screenspot_v2"], 9, lambda r: r["task_family"]), cols=3)
    if rows_by_split["ui_vision"]:
        _save_grid("ui_vision_overlays.png", _pick_balanced(rows_by_split["ui_vision"], 9, lambda r: r["subtype"]), cols=3)
    if rows_by_split["omniact_test"]:
        _save_grid("omniact_test_overlays.png", _pick_balanced(rows_by_split["omniact_test"], 9, lambda r: r["subtype"]), cols=3)

    return saved


def build_sm_dataset(cfg: SmBuildConfig) -> dict[str, Any]:
    """Build `data/unjev/sm` with strict holdout-first zero-leakage filtering."""
    out_root = Path(cfg.out_root)
    for sub in ("steps", "episodes", "previews", "cache", *(f"images/{s}" for s in SM_SPLITS)):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    rows_by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in SM_SPLITS}
    holdout_hashes: set[str] = set()
    holdout_guiact_img_ids: set[str] = set()
    used_browser_sigs: set[str] = set()

    # ------------------------------------------------------------------
    # PHASE 1: Build ALL 5 Holdout Splits FIRST so their image hashes are
    # strictly forbidden from ever appearing in train or val!
    # ------------------------------------------------------------------
    if cfg.include_hf:
        print("[sm] 1/7 Building external holdout: OS-Copilot/ScreenSpot-v2...", flush=True)
        ss_rows, ss_hashes = build_screenspot_v2(cfg.raw_dir / "screenspot_v2", out_root, max_rows=cfg.screenspot_max)
        rows_by_split["screenspot_v2"] = ss_rows
        holdout_hashes.update(ss_hashes)

        print("[sm] 2/7 Building external holdout: ServiceNow/ui-vision...", flush=True)
        uiv_rows, uiv_hashes = build_ui_vision(cfg.raw_dir / "ui_vision", out_root, max_rows=cfg.ui_vision_max)
        rows_by_split["ui_vision"] = uiv_rows
        holdout_hashes.update(uiv_hashes)

        print("[sm] 3/7 Building official holdout: Writer/omniact test...", flush=True)
        oa_te_rows, oa_te_hashes = build_omniact_split(
            cfg.raw_dir / "omniact",
            out_root,
            oa_split="test",
            target_split="omniact_test",
            span_computer=compute_instruction_span,
            forbidden_hashes=holdout_hashes,
            max_rows=cfg.omniact_test_max,
            seed=2001,
        )
        rows_by_split["omniact_test"] = oa_te_rows
        holdout_hashes.update(oa_te_hashes)

        print("[sm] 4/7 Building official holdout: yiye2023/GUIAct test (web-single + web-multi)...", flush=True)
        ga_dir = cfg.raw_dir / "guiact"
        ga_s_te, ga_s_h, ga_s_ids = build_guiact_from_json_and_parquet(
            json_path=ga_dir / "web-single_test_data.json",
            parquet_path=ga_dir / "web-single_test_images.parquet",
            out_root=out_root,
            target_split="guiact_test",
            source_tag="guiact_web_single",
            span_computer=compute_instruction_span,
            forbidden_hashes=holdout_hashes,
            seed=2002,
        )
        holdout_hashes.update(ga_s_h)
        holdout_guiact_img_ids.update(ga_s_ids)

        ga_m_te: list[dict[str, Any]] = []
        if (ga_dir / "web-multi_test_data.json").is_file() and (ga_dir / "web-multi_test_images.parquet").is_file():
            ga_m_te, ga_m_h, ga_m_ids = build_guiact_from_json_and_parquet(
                json_path=ga_dir / "web-multi_test_data.json",
                parquet_path=ga_dir / "web-multi_test_images.parquet",
                out_root=out_root,
                target_split="guiact_test",
                source_tag="guiact_web_multi",
                span_computer=compute_instruction_span,
                forbidden_image_ids=holdout_guiact_img_ids,
                forbidden_hashes=holdout_hashes,
                seed=2003,
            )
            holdout_hashes.update(ga_m_h)
            holdout_guiact_img_ids.update(ga_m_ids)
        rows_by_split["guiact_test"] = ga_s_te + ga_m_te

    print("[sm] 5/7 Building live closed-loop Playwright Chromium browser_holdout...", flush=True)
    bh_episodes = generate_browser_episode_specs(
        "browser_holdout",
        [
            ("in_dist", cfg.browser_holdout_in_dist, BROWSER_FAMILY_WEIGHTS),
            ("ood_visual", cfg.browser_holdout_ood_visual, BROWSER_FAMILY_WEIGHTS),
            ("ood_both", cfg.browser_holdout_ood_both, BROWSER_OOD_TEXT_WEIGHTS),
        ],
        used_browser_sigs,
    )
    bh_rows = render_browser_episodes_parallel(bh_episodes, out_root, max_extra_modes=0, workers=cfg.browser_workers)
    rows_by_split["browser_holdout"] = bh_rows
    holdout_hashes.update(r["image_hash"] for r in bh_rows)
    _write_jsonl(out_root / "episodes" / "browser_holdout.jsonl", [e.to_dict() for e in bh_episodes])

    # ------------------------------------------------------------------
    # PHASE 2: Build VAL Split (disjoint from all 5 holdouts AND train!)
    # ------------------------------------------------------------------
    print("[sm] 6/7 Building val split (GUIAct + OmniAct + Playwright)...", flush=True)
    val_hashes: set[str] = set()
    val_guiact_img_ids: set[str] = set()

    if cfg.include_hf:
        oa_va_rows, oa_va_hashes = build_omniact_split(
            cfg.raw_dir / "omniact",
            out_root,
            oa_split="val",
            target_split="val",
            span_computer=compute_instruction_span,
            forbidden_hashes=holdout_hashes,
            max_rows=cfg.omniact_val_max,
            seed=1001,
        )
        rows_by_split["val"].extend(oa_va_rows)
        val_hashes.update(oa_va_hashes)

        # Deterministic image-level holdout from web-single_train for val (zero image overlap w/ train!)
        ga_dir = cfg.raw_dir / "guiact"
        raw_single_tr = json.loads((ga_dir / "web-single_train_data.json").read_text(encoding="utf-8"))
        all_single_img_ids = sorted({str(r.get("image_id") or "") for r in raw_single_tr if r.get("image_id")})
        all_single_img_ids = [iid for iid in all_single_img_ids if iid not in holdout_guiact_img_ids]
        rng_split = random.Random(20261213)
        rng_split.shuffle(all_single_img_ids)
        # Reserve ~1,600 unique image_ids for val so we get ~1,200 clean English val steps
        val_candidate_ids = set(all_single_img_ids[:1600])
        train_candidate_ids = set(all_single_img_ids[1600:])

        ga_va_quotas = {
            "click": int(cfg.guiact_val_target * 0.62),
            "type": int(cfg.guiact_val_target * 0.16),
            "scroll": int(cfg.guiact_val_target * 0.14),
            "done": int(cfg.guiact_val_target * 0.08),
        }
        ga_va_rows, ga_va_h, ga_va_ids = build_guiact_from_json_and_parquet(
            json_path=ga_dir / "web-single_train_data.json",
            parquet_path=ga_dir / "web-single_train_images.parquet",
            out_root=out_root,
            target_split="val",
            source_tag="guiact_web_single",
            span_computer=compute_instruction_span,
            quotas=ga_va_quotas,
            allowed_image_ids=val_candidate_ids,
            forbidden_image_ids=holdout_guiact_img_ids,
            forbidden_hashes=holdout_hashes | val_hashes,
            seed=1002,
        )
        rows_by_split["val"].extend(ga_va_rows)
        val_hashes.update(ga_va_h)
        val_guiact_img_ids.update(ga_va_ids)
    else:
        train_candidate_ids = None

    bva_episodes = generate_browser_episode_specs(
        "val",
        [("in_dist", cfg.browser_val_episodes, BROWSER_FAMILY_WEIGHTS)],
        used_browser_sigs,
    )
    bva_rows = render_browser_episodes_parallel(bva_episodes, out_root, max_extra_modes=0, workers=cfg.browser_workers)
    bva_rows = [r for r in bva_rows if r["image_hash"] not in holdout_hashes]
    rows_by_split["val"].extend(bva_rows)
    val_hashes.update(r["image_hash"] for r in bva_rows)

    # ------------------------------------------------------------------
    # PHASE 3: Build TRAIN Split (strictly disjoint from holdouts + val!)
    # ------------------------------------------------------------------
    print("[sm] 7/7 Building train split (GUIAct + OmniAct + Playwright)...", flush=True)
    forbid_for_train_hashes = holdout_hashes | val_hashes
    forbid_for_train_img_ids = holdout_guiact_img_ids | val_guiact_img_ids

    if cfg.include_hf:
        oa_tr_rows, oa_tr_h = build_omniact_split(
            cfg.raw_dir / "omniact",
            out_root,
            oa_split="train",
            target_split="train",
            span_computer=compute_instruction_span,
            forbidden_hashes=forbid_for_train_hashes,
            max_rows=cfg.omniact_train_max,
            seed=101,
        )
        rows_by_split["train"].extend(oa_tr_rows)

        ga_dir = cfg.raw_dir / "guiact"
        ga_s_tr, ga_s_tr_h, ga_s_tr_ids = build_guiact_from_json_and_parquet(
            json_path=ga_dir / "web-single_train_data.json",
            parquet_path=ga_dir / "web-single_train_images.parquet",
            out_root=out_root,
            target_split="train",
            source_tag="guiact_web_single",
            span_computer=compute_instruction_span,
            quotas=cfg.guiact_single_train_quotas,
            allowed_image_ids=train_candidate_ids,
            forbidden_image_ids=forbid_for_train_img_ids,
            forbidden_hashes=forbid_for_train_hashes,
            seed=102,
        )
        rows_by_split["train"].extend(ga_s_tr)
        forbid_for_train_img_ids.update(ga_s_tr_ids)

        if (ga_dir / "web-multi_train_data.json").is_file() and (ga_dir / "web-multi_train_images.parquet").is_file():
            ga_m_tr, _, _ = build_guiact_from_json_and_parquet(
                json_path=ga_dir / "web-multi_train_data.json",
                parquet_path=ga_dir / "web-multi_train_images.parquet",
                out_root=out_root,
                target_split="train",
                source_tag="guiact_web_multi",
                span_computer=compute_instruction_span,
                quotas=cfg.guiact_multi_train_quotas,
                forbidden_image_ids=forbid_for_train_img_ids,
                forbidden_hashes=forbid_for_train_hashes,
                seed=103,
            )
            rows_by_split["train"].extend(ga_m_tr)

    btr_episodes = generate_browser_episode_specs(
        "train",
        [("in_dist", cfg.browser_train_episodes, BROWSER_FAMILY_WEIGHTS)],
        used_browser_sigs,
    )
    btr_rows = render_browser_episodes_parallel(
        btr_episodes,
        out_root,
        max_extra_modes=cfg.browser_max_extra_modes_train,
        workers=cfg.browser_workers,
    )
    btr_rows = [r for r in btr_rows if r["image_hash"] not in forbid_for_train_hashes]
    rows_by_split["train"].extend(btr_rows)

    # Assign contiguous row_id per split and write JSONLs
    split_summaries: dict[str, dict[str, Any]] = {}
    for split in SM_SPLITS:
        rows = rows_by_split[split]
        # Ensure globally unique step_ids and contiguous row_ids
        for rid, r in enumerate(rows):
            r["row_id"] = rid
            r["step_id"] = f"{split}_{rid:06d}"
        _write_jsonl(out_root / "steps" / f"{split}.jsonl", rows)
        split_summaries[split] = _summarize_split(rows)

    # Generate visual preview contact sheets
    previews = _build_sm_previews(out_root, rows_by_split) if cfg.generate_previews else []

    # SHA-256 manifest with full Apache-2.0/MIT provenance
    tracked = [f"steps/{s}.jsonl" for s in SM_SPLITS] + ["episodes/browser_holdout.jsonl"]
    sha_map = {rel: sha256_file(out_root / rel) for rel in tracked}

    manifest = {
        "schema_version": SM_SCHEMA_VERSION,
        "dataset_name": "unjev-sm",
        "width": SM_WIDTH,
        "height": SM_HEIGHT,
        "action_types": list(SM_ACTION_TYPES),
        "key_vocab": list(SM_KEY_VOCAB),
        "txt_max_len": SM_TXT_MAX_LEN,
        "action_dim": SM_ACTION_DIM,
        "span_tokenizer_model_id": SM_MODEL_ID,
        "browser_seed_namespaces": BROWSER_SPLIT_SEED_BASES,
        "browser_holdout_episodes": len(bh_episodes),
        "sources_and_licenses": {
            "yiye2023/GUIAct": "apache-2.0",
            "Writer/omniact": "mit",
            "OS-Copilot/ScreenSpot-v2": "apache-2.0 (external zero-shot holdout only)",
            "ServiceNow/ui-vision": "mit (external zero-shot holdout only)",
            "unjev/sm_env (Playwright Chromium)": "apache-2.0",
        },
        "splits": split_summaries,
        "previews": previews,
        "sha256": sha_map,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Run immediate strict zero-leakage verification!
    audit = verify_sm_dataset_integrity(out_root, check_all_images=False)
    manifest["integrity_audit"] = audit
    return manifest
