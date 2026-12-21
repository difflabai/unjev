#!/usr/bin/env python3
"""Generate additive zero-shortcut, zero-leakage V4 episodes and build train_v4/val_v4.jsonl (CPU-only).

Preserves `train_v3.jsonl` and `val_v3.jsonl` 100% untouched AND writes `steps/{train_v4,val_v4}.jsonl`
with byte-identical prefixes (`0..117,625` and `0..3,964`) so `extract_sm_qkv_cache.py --append-from`
reuses all existing QKV cache shards (train -> v2 -> v3 -> v4) with ZERO bytes copied!

Use `--smoke --out-root /tmp/unjev_v4_smoke` for fast CPU-only verification against all 4,425 holdout
images in `data/unjev/md` without writing a single byte to `data/unjev/md`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image
from playwright.sync_api import sync_playwright

from unjev.md_data.dedup import HoldoutImageBlocklist, compute_image_fingerprints
from unjev.md_data.hf_adapters import SM_HOLDOUT_SPLITS
from unjev.md_data.integrity import _FORBIDDEN_TASK_RE
from unjev.md_env.browser_env import _extract_dom_boxes, _hit_test_uid
from unjev.md_env.schema import (
    MD_HEIGHT,
    MD_PREV_ACTIONS_LEN,
    MD_WIDTH,
    horizon_bucket,
)
from unjev.md_env.v4_apps import (
    V4_SEED_BASES,
    V4_WEB_THEMES,
    _ENTER_WORD_RE,
    _EXTRA_DINO_RE,
    _IMPLICIT_FORBIDDEN_VERB_RE,
    _SHORTCUT_RE,
    MdProximityDodgeV2Game,
    make_md_v4_app,
)
from unjev.md_env.wait_apps import WaitAction
from unjev.sm_bridge.evaluation import score_sm_action
from unjev.sm_data.integrity import sha256_file
from unjev.sm_env.schema import SM_KEY_TO_ID
from unjev.sm_models.action_codec import (
    SmAction,
    decode_sm_action_vector,
    encode_sm_action_vector,
)
from unjev.vlm.visual101m import compute_instruction_span, decode_instruction_span

# Full-scale defaults targeting ~13,250 train (~4.7k dodge_v2, ~5.55k search_type_v2, ~3.0k single_key_v2)
# and ~505 val (~168 dodge_v2, ~200 search_type_v2, ~136 single_key_v2).
DEFAULT_TRAIN_DODGE = 2400
DEFAULT_TRAIN_SEARCH = 1175
DEFAULT_TRAIN_SINGLE_KEY = 668
DEFAULT_VAL_DODGE = 84
DEFAULT_VAL_SEARCH = 42
DEFAULT_VAL_SINGLE_KEY = 30

# Compact smoke defaults (~160 train rows + ~70 val rows across all 3 families).
SMOKE_TRAIN_DODGE = 24
SMOKE_TRAIN_SEARCH = 18
SMOKE_TRAIN_SINGLE_KEY = 10
SMOKE_VAL_DODGE = 12
SMOKE_VAL_SEARCH = 8
SMOKE_VAL_SINGLE_KEY = 6


def _build_specs(
    *,
    split: str,
    n_dodge: int,
    n_search: int,
    n_single_key: int,
) -> list[dict[str, Any]]:
    base = V4_SEED_BASES[split]
    specs: list[dict[str, Any]] = []
    out_split = f"{split}_v4"

    for i in range(int(n_dodge)):
        specs.append(
            {
                "episode_id": f"md_{split}_v4_dodge_{i:05d}",
                "split": out_split,
                "img_subdir": split,
                "pillar": "pillar3_game",
                "task_family": "md_proximity_dodge_v2",
                "theme": None,
                "seed": base + i,
            }
        )
    for i in range(int(n_search)):
        specs.append(
            {
                "episode_id": f"md_{split}_v4_search_{i:05d}",
                "split": out_split,
                "img_subdir": split,
                "pillar": "pillar2_web",
                "task_family": "md_search_type_v2",
                "theme": V4_WEB_THEMES[i % len(V4_WEB_THEMES)],
                "seed": base + 200_000 + i,
            }
        )
    for i in range(int(n_single_key)):
        specs.append(
            {
                "episode_id": f"md_{split}_v4_skey_{i:05d}",
                "split": out_split,
                "img_subdir": split,
                "pillar": "pillar2_web",
                "task_family": "md_single_key_v2",
                "theme": V4_WEB_THEMES[i % len(V4_WEB_THEMES)],
                "seed": base + 400_000 + i,
            }
        )
    return specs


def _prev_actions_dicts(history: list[WaitAction], max_len: int = MD_PREV_ACTIONS_LEN) -> list[dict[str, Any]]:
    if not history:
        return []
    return [a.to_dict() for a in reversed(history[-max_len:])]


def _assert_text_clean(text: str, *, where: str) -> None:
    m_forb = _FORBIDDEN_TASK_RE.search(text)
    if m_forb:
        raise RuntimeError(f"Forbidden task term {m_forb.group(0)!r} in {where}")
    m_dino = _EXTRA_DINO_RE.search(text)
    if m_dino:
        raise RuntimeError(f"Forbidden dino term {m_dino.group(0)!r} in {where}")
    m_short = _SHORTCUT_RE.search(text)
    if m_short:
        raise RuntimeError(f"Shortcut word {m_short.group(0)!r} in {where}")


def _render_worker_chunk(args: tuple[list[dict[str, Any]], str, int]) -> list[dict[str, Any]]:
    """Run inside one CPU ProcessPool worker with a persistent headless Chromium instance."""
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
        page_errors: list[str] = []
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.goto("about:blank", wait_until="load")

        for sd in spec_dicts:
            app = make_md_v4_app(sd["task_family"], seed=int(sd["seed"]), theme=sd["theme"])
            ep_id = str(sd["episode_id"])
            img_subdir = str(sd["img_subdir"])
            img_dir = out_root / "images" / "v4_aug" / img_subdir
            img_dir.mkdir(parents=True, exist_ok=True)

            _assert_text_clean(app.instruction, where=f"instruction of {ep_id}")
            if app.family == "md_single_key_v2" and _ENTER_WORD_RE.search(app.instruction):
                raise RuntimeError(f"Forbidden 'enter' word in single_key_v2 instruction of {ep_id}")
            if app.family == "md_search_type_v2" and getattr(app, "is_implicit_prompt", False):
                if _IMPLICIT_FORBIDDEN_VERB_RE.search(app.instruction):
                    raise RuntimeError(f"Explicit verb leaked into implicit prompt of {ep_id}: {app.instruction!r}")

            ep_rows: list[dict[str, Any]] = []
            action_history: list[WaitAction] = []
            cached_dodge_boxes: dict[str, tuple[float, float, float, float]] = {}
            is_subsampled_dodge = isinstance(app, MdProximityDodgeV2Game)
            total_steps = 0

            for step_idx in range(max_steps_cap):
                if hasattr(app, "has_collision") and app.has_collision():
                    raise RuntimeError(f"Collision detected before step {step_idx} of {ep_id}")

                html = app.render_html()
                _assert_text_clean(html, where=f"HTML of {ep_id}_s{step_idx:02d}")
                if app.family == "md_single_key_v2" and _ENTER_WORD_RE.search(html):
                    raise RuntimeError(f"Forbidden 'enter' word in HTML of {ep_id}_s{step_idx:02d}")
                if "caret" in html.lower() or "scroll-track" in html.lower() or "rows 1-" in html.lower():
                    raise RuntimeError(f"Forbidden fake caret/scroll-track/rows cue in HTML of {ep_id}_s{step_idx:02d}")

                # Determine whether this step is materialized (all steps for web apps; curated subset for dodge_v2)
                if is_subsampled_dodge:
                    # Peek whether this step is kept (DONE or in keep_step_indices)
                    will_keep = bool(
                        (app._is_finished() and app.keep_done)
                        or (not app._is_finished() and step_idx in app.keep_step_indices)
                    )
                else:
                    will_keep = True

                dom_boxes: dict[str, tuple[float, float, float, float]] = {}
                if will_keep:
                    page.set_content(html, wait_until="load")
                    page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")
                    if page_errors:
                        raise RuntimeError(f"JS pageerror in {ep_id}_s{step_idx:02d}: {page_errors[-1]}")
                    dom_boxes = _extract_dom_boxes(page, MD_WIDTH, MD_HEIGHT)
                    if is_subsampled_dodge and "btn_evade" in dom_boxes:
                        cached_dodge_boxes = dict(dom_boxes)
                elif is_subsampled_dodge and app.input_mode == "click_only" and app._in_trigger_window():
                    # Need real Playwright DOM box for click prev_actions if not already cached
                    if "btn_evade" not in cached_dodge_boxes:
                        page.set_content(html, wait_until="load")
                        page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")
                        if page_errors:
                            raise RuntimeError(f"JS pageerror in {ep_id}_s{step_idx:02d}: {page_errors[-1]}")
                        cached_dodge_boxes = _extract_dom_boxes(page, MD_WIDTH, MD_HEIGHT)
                    dom_boxes = cached_dodge_boxes

                act, valids, req_focus, subtype = app.oracle_step(dom_boxes, compute_instruction_span)
                if act.type == "key":
                    if act.key not in SM_KEY_TO_ID or act.key == "<NONE>":
                        raise RuntimeError(f"Unsupported codec key {act.key!r} in {ep_id}_s{step_idx:02d}")
                    if app.family == "md_proximity_dodge_v2" and "<button" in html.lower():
                        raise RuntimeError(f"On-screen button rendered in KEY-only dodge step {ep_id}_s{step_idx:02d}")

                if will_keep:
                    raw_png = page.screenshot(type="png")
                    with Image.open(io.BytesIO(raw_png)) as im:
                        rgb = im.convert("RGB")
                        if rgb.size != (MD_WIDTH, MD_HEIGHT):
                            raise RuntimeError(f"Wrong screenshot size {rgb.size} for {ep_id}_s{step_idx:02d}")
                        img_hash = hashlib.sha256(rgb.tobytes()).hexdigest()[:24]
                        rel_path = f"images/v4_aug/{img_subdir}/{ep_id}_s{step_idx:02d}.png"
                        rgb.save(out_root / rel_path, format="PNG", compress_level=1)

                    body_part = html.split("<body>", 1)[1] if "<body>" in html else html
                    inline_done_visible = bool(
                        act.type == "done"
                        and ("<button" in body_part.lower() or "<input" in body_part.lower())
                    )
                    prev_acts = _prev_actions_dicts(action_history)
                    ep_rows.append(
                        {
                            "row_id": -1,
                            "step_id": f"{ep_id}_s{step_idx:02d}",
                            "episode_id": ep_id,
                            "step_idx": step_idx,
                            "split": str(sd["split"]),
                            "source": app.pillar,
                            "holdout_bucket": "in_dist",
                            "task_family": app.family,
                            "subtype": subtype,
                            "image_path": rel_path,
                            "image_hash": img_hash,
                            "width": MD_WIDTH,
                            "height": MD_HEIGHT,
                            "instruction": app.instruction,
                            "action": act.to_dict(),
                            "valid_actions": valids,
                            "is_multimodal_discrete": len(valids) >= 2,
                            "is_alt_mode": False,
                            "horizon_len": 0,
                            "horizon_bucket": "long",
                            "requires_focus_click": bool(req_focus),
                            "prev_actions": prev_acts,
                            "meta": {
                                "theme": app.theme,
                                "seed": int(sd["seed"]),
                                "sub_kind": str(getattr(app, "sub_kind", getattr(app, "input_mode", ""))),
                                "domain": str(getattr(app, "domain", "")),
                                "is_implicit_prompt": bool(getattr(app, "is_implicit_prompt", False)),
                                "has_nearby_btn": bool(getattr(app, "has_nearby_btn", False)),
                                "inline_done_visible": inline_done_visible,
                                "subtle_done": bool(getattr(app, "subtle_done", False)),
                                "subsampled_episode": bool(is_subsampled_dodge),
                            },
                        }
                    )

                if act.type == "click":
                    if will_keep:
                        hit_uid = _hit_test_uid(page, act.x, act.y, MD_WIDTH, MD_HEIGHT)
                        expected_uids = {str(v.get("mode_id", "")) for v in valids}
                        if hit_uid not in expected_uids:
                            raise RuntimeError(
                                f"Click hit-test mismatch in {ep_id}_s{step_idx:02d}: hit={hit_uid!r}, expected={expected_uids}"
                            )
                    else:
                        hit_uid = str(valids[0]["mode_id"])
                else:
                    hit_uid = ""

                app.apply(act, hit_uid)
                if hasattr(app, "has_collision") and app.has_collision():
                    raise RuntimeError(f"Collision detected after step {step_idx} of {ep_id}")
                action_history.append(act)
                total_steps += 1
                if app.done or act.type == "done":
                    break

            if not app.done:
                raise RuntimeError(f"Episode {ep_id} did not terminate with DONE within {max_steps_cap} steps")

            h_len = total_steps
            h_bkt = horizon_bucket(h_len)
            for r in ep_rows:
                r["horizon_len"] = h_len
                r["horizon_bucket"] = h_bkt
            all_rows.extend(ep_rows)

        context.close()
        browser.close()
    return all_rows


def _render_parallel(
    specs: list[dict[str, Any]],
    out_root: Path,
    *,
    workers: int,
    max_steps_cap: int = 28,
) -> list[dict[str, Any]]:
    if not specs:
        return []
    n_workers = max(1, min(int(workers), len(specs)))
    if n_workers == 1:
        rows = _render_worker_chunk((specs, str(out_root), int(max_steps_cap)))
    else:
        chunks: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
        for i, sp in enumerate(specs):
            chunks[i % n_workers].append(sp)
        rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_render_worker_chunk, (ch, str(out_root), int(max_steps_cap))) for ch in chunks if ch]
            for fut in as_completed(futs):
                rows.extend(fut.result())
    rows.sort(key=lambda r: (str(r["episode_id"]), int(r["step_idx"])))
    return rows


def _build_holdout_blocklist(
    holdout_root: Path,
    *,
    mad_threshold: float = 3.0,
    io_workers: int = 4,
) -> HoldoutImageBlocklist:
    steps_dir = holdout_root / "steps"
    holdout_paths: set[str] = set()
    for sp in SM_HOLDOUT_SPLITS:
        p = steps_dir / f"{sp}.jsonl"
        if not p.is_file():
            raise FileNotFoundError(f"Missing holdout split: {p}")
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    holdout_paths.add(str(json.loads(ln)["image_path"]))

    def _fp(rel: str):
        with Image.open(holdout_root / rel) as im:
            return compute_image_fingerprints(im)

    bl = HoldoutImageBlocklist(mad_threshold=mad_threshold)
    with ThreadPoolExecutor(max_workers=max(1, int(io_workers))) as ex:
        for sha, dh, t16 in ex.map(_fp, sorted(holdout_paths)):
            if sha not in bl.sha_set:
                bl.sha_set.add(sha)
                bl.dhash_set.add(dh)
                bl._thumbs_list.append(t16)
    bl.finalize()
    return bl


def _audit_new_rows(
    *,
    img_root: Path,
    blocklist: HoldoutImageBlocklist,
    train_new: list[dict[str, Any]],
    val_new: list[dict[str, Any]],
    existing_train_rows: list[dict[str, Any]],
    existing_val_rows: list[dict[str, Any]],
    io_workers: int = 4,
) -> dict[str, Any]:
    errors: list[str] = []
    new_paths = sorted({str(r["image_path"]) for r in train_new + val_new})

    def _check_img(rel: str) -> tuple[str, bool, bool, str]:
        p = img_root / rel
        if not p.is_file():
            return (rel, False, True, "")
        with Image.open(p) as im:
            dim_ok = im.size == (MD_WIDTH, MD_HEIGHT)
            blocked, reason, _, _ = blocklist.check_image(im)
        return (rel, True, dim_ok, reason if blocked else "")

    missing_imgs = 0
    wrong_dim = 0
    sha_coll = 0
    mad_coll = 0
    with ThreadPoolExecutor(max_workers=max(1, int(io_workers))) as ex:
        for _, exists, dim_ok, reason in ex.map(_check_img, new_paths):
            if not exists:
                missing_imgs += 1
            else:
                if not dim_ok:
                    wrong_dim += 1
                if reason == "sha256":
                    sha_coll += 1
                elif reason:
                    mad_coll += 1

    tr_all = existing_train_rows + train_new
    va_all = existing_val_rows + val_new
    tr_eps = {str(r["episode_id"]) for r in tr_all}
    va_eps = {str(r["episode_id"]) for r in va_all}
    ep_overlap = tr_eps & va_eps

    tr_hashes = {str(r["image_hash"]) for r in tr_all}
    va_hashes = {str(r["image_hash"]) for r in va_all}
    hash_overlap = tr_hashes & va_hashes

    bad_spans = 0
    bad_prev = 0
    bad_horizons = 0
    forbidden_hits = 0
    shortcut_instr_hits = 0
    single_key_enter_leaks = 0
    implicit_verb_leaks = 0
    bad_keys = 0
    non_key_only_kbd = 0
    oracle_misses = 0
    total_checked = 0

    for rows in (train_new, val_new):
        by_ep: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_ep.setdefault(str(r["episode_id"]), []).append(r)
        for ep_rows in by_ep.values():
            ep_rows.sort(key=lambda x: int(x["step_idx"]))
            instrs = {str(r["instruction"]) for r in ep_rows}
            h_lens = {int(r["horizon_len"]) for r in ep_rows}
            if len(instrs) != 1 or len(h_lens) != 1:
                bad_horizons += 1
            h_len = int(ep_rows[0]["horizon_len"])
            h_bkt = horizon_bucket(h_len)
            subsampled = bool(ep_rows[0].get("meta", {}).get("subsampled_episode", False))
            if not subsampled and h_len != len(ep_rows):
                bad_horizons += 1

            hist: list[dict[str, Any]] = []
            prev_sidx = -1
            for idx, r in enumerate(ep_rows):
                total_checked += 1
                s_idx = int(r["step_idx"])
                if str(r["horizon_bucket"]) != h_bkt or h_len < 1 or s_idx < 0 or s_idx >= h_len:
                    bad_horizons += 1
                if subsampled:
                    if s_idx <= prev_sidx:
                        bad_horizons += 1
                    pa = r.get("prev_actions")
                    expected_len = min(s_idx, MD_PREV_ACTIONS_LEN)
                    if not isinstance(pa, list) or len(pa) != expected_len:
                        bad_prev += 1
                else:
                    if s_idx != idx:
                        bad_horizons += 1
                    expected_prev = list(reversed(hist[-MD_PREV_ACTIONS_LEN:]))
                    if r.get("prev_actions") != expected_prev:
                        bad_prev += 1
                prev_sidx = s_idx

                act = r["action"]
                atype = str(act["type"])
                instr = str(r.get("instruction", ""))
                fam = str(r.get("task_family", ""))

                if atype == "type":
                    s0, s1 = int(act.get("span_start", 0)), int(act.get("span_end", 0))
                    if s0 <= 0 or s1 < s0 or decode_instruction_span(instr, s0, s1) != str(act.get("text", "")):
                        bad_spans += 1
                if atype == "key":
                    k = str(act.get("key", "")).lower()
                    if k not in SM_KEY_TO_ID or k == "<none>":
                        bad_keys += 1
                    valids = list(r.get("valid_actions") or [])
                    if len(valids) != 1 or valids[0].get("type") != "key" or valids[0].get("key") != k:
                        non_key_only_kbd += 1

                if fam == "md_single_key_v2" and _ENTER_WORD_RE.search(instr):
                    single_key_enter_leaks += 1
                if fam == "md_search_type_v2" and r.get("meta", {}).get("is_implicit_prompt", False):
                    if _IMPLICIT_FORBIDDEN_VERB_RE.search(instr):
                        implicit_verb_leaks += 1

                # Codec 6-class round-trip + exact_step_match via canonical SmValEvaluator scorer
                sm_act = SmAction.from_dict(act)
                vec6 = encode_sm_action_vector(sm_act, num_action_types=6)
                dec_act = decode_sm_action_vector(
                    vec6,
                    instruction=instr,
                    unscale_gated_xy=False,
                    span_decoder=decode_instruction_span,
                )
                sc = score_sm_action(dec_act, r)
                if not sc["exact_match"]:
                    oracle_misses += 1

                if (
                    _FORBIDDEN_TASK_RE.search(fam)
                    or _FORBIDDEN_TASK_RE.search(instr)
                    or _EXTRA_DINO_RE.search(fam)
                    or _EXTRA_DINO_RE.search(instr)
                ):
                    forbidden_hits += 1
                if _SHORTCUT_RE.search(instr):
                    shortcut_instr_hits += 1
                hist.append(act)

    oracle_exact_step_match = (total_checked - oracle_misses) / float(max(1, total_checked))
    checks = {
        "missing_imgs": missing_imgs,
        "wrong_dim_imgs": wrong_dim,
        "holdout_sha_collisions": sha_coll,
        "holdout_dhash_or_mad_collisions": mad_coll,
        "train_val_episode_overlap": len(ep_overlap),
        "train_val_image_hash_overlap": len(hash_overlap),
        "bad_type_spans": bad_spans,
        "bad_keys": bad_keys,
        "non_key_only_key_steps": non_key_only_kbd,
        "single_key_enter_leaks": single_key_enter_leaks,
        "implicit_verb_leaks": implicit_verb_leaks,
        "bad_prev_actions": bad_prev,
        "bad_horizons": bad_horizons,
        "forbidden_arena_or_dino_rows": forbidden_hits,
        "shortcut_instruction_rows": shortcut_instr_hits,
        "oracle_misses": oracle_misses,
    }
    for k, v in checks.items():
        if v > 0:
            errors.append(f"{k}={v}")
    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "oracle_exact_step_match": round(oracle_exact_step_match, 6),
        "holdout_unique_images": len(blocklist),
        "checks": checks,
    }


def _write_v4_jsonl(
    *,
    base_jsonl: Path,
    out_jsonl: Path,
    base_count: int,
    new_rows: list[dict[str, Any]],
) -> tuple[str, int]:
    """Write out_jsonl with EXACT raw-byte prefix of base_jsonl + appended new_rows."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    raw_prefix = base_jsonl.read_bytes()
    if raw_prefix and not raw_prefix.endswith(b"\n"):
        raw_prefix = raw_prefix + b"\n"

    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("wb") as f:
        f.write(raw_prefix)
        for offset, row in enumerate(new_rows):
            row["row_id"] = base_count + offset
            line = (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
            f.write(line)
    os.replace(tmp, out_jsonl)
    return sha256_file(out_jsonl), base_count + len(new_rows)


def _write_rows_jsonl(out_jsonl: Path, rows: list[dict[str, Any]]) -> str:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("wb") as f:
        for idx, row in enumerate(rows):
            row_copy = dict(row)
            row_copy["row_id"] = idx
            f.write((json.dumps(row_copy, separators=(",", ":")) + "\n").encode("utf-8"))
    os.replace(tmp, out_jsonl)
    return sha256_file(out_jsonl)


def _summarize_split(base_rows: list[dict[str, Any]], add_rows: list[dict[str, Any]]) -> dict[str, Any]:
    all_rows = base_rows + add_rows
    at_add = Counter(r["action"]["type"] for r in add_rows)
    at_all = Counter(r["action"]["type"] for r in all_rows)
    fam_add = Counter(r["task_family"] for r in add_rows)
    key_add = Counter(r["action"]["key"] for r in add_rows if r["action"]["type"] == "key")
    key_all = Counter(r["action"]["key"] for r in all_rows if r["action"]["type"] == "key")

    # Combined v3 + v4 proximity dodge balance
    dodge_all = [r for r in all_rows if r.get("task_family") in ("md_proximity_dodge", "md_proximity_dodge_v2")]
    dodge_waits = sum(1 for r in dodge_all if r["action"]["type"] == "wait")
    dodge_trigs = sum(1 for r in dodge_all if r["action"]["type"] in ("click", "key"))

    # Search_type_v2 detailed stats
    srch = [r for r in add_rows if r.get("task_family") == "md_search_type_v2"]
    srch_types = [r for r in srch if r["action"]["type"] == "type"]
    srch_type_af = sum(1 for r in srch_types if not r.get("prev_actions"))
    srch_type_imp = sum(1 for r in srch_types if r.get("meta", {}).get("is_implicit_prompt", False))
    srch_shapes = Counter(
        ("contact_id" if str(r.get("subtype", "")).endswith("contact_id") else str(r.get("subtype", "")).split("_")[-1])
        for r in srch_types
    )
    srch_post_type_enter = [
        r
        for r in srch
        if r["action"]["type"] == "key"
        and r["action"].get("key") == "enter"
        and r.get("prev_actions")
        and r["prev_actions"][0].get("type") == "type"
    ]
    srch_post_type_enter_with_btn = sum(1 for r in srch_post_type_enter if "_with_btn" in str(r.get("subtype", "")))
    srch_done_plens = Counter(len(r.get("prev_actions") or []) for r in srch if r["action"]["type"] == "done")

    # Overall post-TYPE action breakdown
    post_type_all = Counter(
        r["action"]["type"]
        for r in all_rows
        if r.get("prev_actions") and r["prev_actions"][0].get("type") == "type"
    )

    return {
        "base_rows": len(base_rows),
        "appended_rows": len(add_rows),
        "total_rows": len(all_rows),
        "appended_action_types": dict(sorted(at_add.items())),
        "overall_action_types": dict(sorted(at_all.items())),
        "appended_families": dict(sorted(fam_add.items())),
        "appended_keys": dict(sorted(key_add.items())),
        "overall_keys": dict(sorted(key_all.items())),
        "overall_post_type_actions": dict(sorted(post_type_all.items())),
        "combined_dodge_waits": int(dodge_waits),
        "combined_dodge_triggers": int(dodge_trigs),
        "combined_dodge_wait_to_trigger_ratio": round(dodge_waits / float(max(1, dodge_trigs)), 4),
        "combined_dodge_trigger_share_pct": round(100.0 * dodge_trigs / float(max(1, len(all_rows))), 3),
        "search_v2_type_total": len(srch_types),
        "search_v2_type_autofocus_pct": round(100.0 * srch_type_af / float(max(1, len(srch_types))), 2),
        "search_v2_type_implicit_pct": round(100.0 * srch_type_imp / float(max(1, len(srch_types))), 2),
        "search_v2_type_shapes": dict(sorted(srch_shapes.items())),
        "search_v2_post_type_enter": len(srch_post_type_enter),
        "search_v2_post_type_enter_with_btn": int(srch_post_type_enter_with_btn),
        "search_v2_done_prev_lens": {str(k): int(v) for k, v in sorted(srch_done_plens.items())},
    }


def _dry_run_counts(specs: list[dict[str, Any]], label: str) -> None:
    dummy_boxes = {
        "btn_evade": (0.6, 0.8, 0.85, 0.9),
        "search_inp": (0.2, 0.3, 0.7, 0.4),
        "sec_inp": (0.2, 0.5, 0.7, 0.6),
        "btn_search": (0.72, 0.3, 0.88, 0.4),
        "btn_apply": (0.72, 0.5, 0.88, 0.6),
        "btn_confirm": (0.72, 0.5, 0.88, 0.6),
        "res_open_0": (0.2, 0.45, 0.85, 0.55),
        "sk_tab_0": (0.15, 0.3, 0.45, 0.38),
        "sk_bs_inp": (0.2, 0.3, 0.7, 0.4),
        "btn_sk_confirm": (0.7, 0.7, 0.88, 0.78),
    }
    atypes = Counter()
    fams = Counter()
    keys = Counter()
    total = 0
    for sd in specs:
        app = make_md_v4_app(sd["task_family"], seed=int(sd["seed"]), theme=sd["theme"])
        _assert_text_clean(app.instruction, where=f"instruction of {sd['episode_id']}")
        is_sub = isinstance(app, MdProximityDodgeV2Game)
        for s_idx in range(28):
            html = app.render_html()
            _assert_text_clean(html, where=f"HTML of {sd['episode_id']}")
            act, valids, _, _ = app.oracle_step(dummy_boxes, compute_instruction_span)
            keep = app.should_keep_step(s_idx, act) if is_sub else True
            if keep:
                atypes[act.type] += 1
                fams[app.family] += 1
                if act.type == "key":
                    keys[act.key] += 1
                total += 1
            hit_uid = valids[0]["mode_id"] if act.type == "click" else ""
            app.apply(act, hit_uid)
            if app.done or act.type == "done":
                break
        assert app.done, f"Dry-run episode did not finish: {sd}"
    print(
        f"[dry-run:{label}] eps={len(specs)} rows={total} "
        f"action_types={dict(sorted(atypes.items()))} "
        f"fams={dict(sorted(fams.items()))} keys={dict(sorted(keys.items()))}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Augment train_v3/val_v3 with zero-shortcut V4 tasks into train_v4/val_v4 (CPU-only)."
    )
    p.add_argument("--md-root", type=Path, default=Path("data/unjev/md"), help="Read-only base md dataset root (train_v3/val_v3 + 5 holdouts).")
    p.add_argument("--out-root", type=Path, default=None, help="Output root (defaults to --md-root; MUST be separate when using --smoke).")
    p.add_argument("--workers", type=int, default=4, help="CPU Chromium worker processes (keep <=4 while GPU training is active).")
    p.add_argument("--smoke", action="store_true", help="Run compact ~160-row smoke generation covering all 3 families.")
    p.add_argument("--num-train-dodge", type=int, default=None)
    p.add_argument("--num-train-search", type=int, default=None)
    p.add_argument("--num-train-single-key", type=int, default=None)
    p.add_argument("--num-val-dodge", type=int, default=None)
    p.add_argument("--num-val-search", type=int, default=None)
    p.add_argument("--num-val-single-key", type=int, default=None)
    p.add_argument("--mad-threshold", type=float, default=3.0)
    p.add_argument("--skip-base-prefix", action="store_true", help="Write only standalone new rows without copying train_v3/val_v3 prefix.")
    p.add_argument("--clean-images", action="store_true", help="Remove existing images/v4_aug in out-root before rendering.")
    p.add_argument("--dry-run", action="store_true", help="Simulate state machines & regex checks without Chromium rendering.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args = parse_args(argv)
    t0 = time.time()

    md_root = args.md_root.resolve()
    out_root = args.out_root.resolve() if args.out_root is not None else md_root

    if args.smoke and out_root == Path("data/unjev/md").resolve():
        raise ValueError("Refusing to run --smoke directly against data/unjev/md; pass --out-root /tmp/unjev_v4_smoke.")

    n_tr_dodge = args.num_train_dodge if args.num_train_dodge is not None else (SMOKE_TRAIN_DODGE if args.smoke else DEFAULT_TRAIN_DODGE)
    n_tr_srch = args.num_train_search if args.num_train_search is not None else (SMOKE_TRAIN_SEARCH if args.smoke else DEFAULT_TRAIN_SEARCH)
    n_tr_skey = args.num_train_single_key if args.num_train_single_key is not None else (SMOKE_TRAIN_SINGLE_KEY if args.smoke else DEFAULT_TRAIN_SINGLE_KEY)
    n_va_dodge = args.num_val_dodge if args.num_val_dodge is not None else (SMOKE_VAL_DODGE if args.smoke else DEFAULT_VAL_DODGE)
    n_va_srch = args.num_val_search if args.num_val_search is not None else (SMOKE_VAL_SEARCH if args.smoke else DEFAULT_VAL_SEARCH)
    n_va_skey = args.num_val_single_key if args.num_val_single_key is not None else (SMOKE_VAL_SINGLE_KEY if args.smoke else DEFAULT_VAL_SINGLE_KEY)

    train_specs = _build_specs(split="train", n_dodge=n_tr_dodge, n_search=n_tr_srch, n_single_key=n_tr_skey)
    val_specs = _build_specs(split="val", n_dodge=n_va_dodge, n_search=n_va_srch, n_single_key=n_va_skey)

    if args.dry_run:
        _dry_run_counts(train_specs, "train_v4_new")
        _dry_run_counts(val_specs, "val_v4_new")
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    v4_img_root = out_root / "images" / "v4_aug"
    if args.clean_images and v4_img_root.exists():
        print(f"[v4-aug] Cleaning stale {v4_img_root}...", flush=True)
        shutil.rmtree(v4_img_root)

    base_steps_dir = md_root / "steps"
    out_steps_dir = out_root / "steps"
    out_steps_dir.mkdir(parents=True, exist_ok=True)

    train_base = base_steps_dir / "train_v3.jsonl"
    val_base = base_steps_dir / "val_v3.jsonl"
    train_base_sha_before = sha256_file(train_base)
    val_base_sha_before = sha256_file(val_base)

    existing_train = [json.loads(ln) for ln in train_base.read_text(encoding="utf-8").splitlines() if ln.strip()]
    existing_val = [json.loads(ln) for ln in val_base.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(
        f"[v4-aug] Loaded untouched v3 prefixes: train_v3={len(existing_train)} ({train_base_sha_before[:12]}), "
        f"val_v3={len(existing_val)} ({val_base_sha_before[:12]})",
        flush=True,
    )

    io_workers = max(1, min(4, int(args.workers)))
    print(f"[v4-aug] Building 5-holdout SHA-256 + dHash + MAD<{args.mad_threshold} blocklist (io_workers={io_workers})...", flush=True)
    blocklist = _build_holdout_blocklist(md_root, mad_threshold=args.mad_threshold, io_workers=io_workers)
    print(f"[v4-aug] Blocklist ready: {len(blocklist)} unique holdout images.", flush=True)

    print(
        f"[v4-aug] Rendering {len(train_specs)} train_v4 + {len(val_specs)} val_v4 zero-shortcut episodes "
        f"across {args.workers} CPU Chromium worker(s) into {out_root}...",
        flush=True,
    )
    t_ren = time.time()
    train_new = _render_parallel(train_specs, out_root, workers=args.workers)
    val_new = _render_parallel(val_specs, out_root, workers=args.workers)
    print(
        f"[v4-aug] Rendered train_new={len(train_new)} rows, val_new={len(val_new)} rows in {time.time() - t_ren:.1f}s",
        flush=True,
    )

    print("[v4-aug] Auditing zero-shortcut, zero-leakage, holdout collisions, codec round-trip, oracle exact_step_match=1.0000...", flush=True)
    audit = _audit_new_rows(
        img_root=out_root,
        blocklist=blocklist,
        train_new=train_new,
        val_new=val_new,
        existing_train_rows=existing_train,
        existing_val_rows=existing_val,
        io_workers=io_workers,
    )
    if not audit["passed"]:
        raise RuntimeError(f"V4 augmentation integrity audit FAILED: {audit['errors']}")

    train_v4_path = out_steps_dir / "train_v4.jsonl"
    val_v4_path = out_steps_dir / "val_v4.jsonl"

    if args.skip_base_prefix:
        tr_v4_sha = _write_rows_jsonl(train_v4_path, train_new)
        va_v4_sha = _write_rows_jsonl(val_v4_path, val_new)
        prefix_verified = False
    else:
        tr_v4_sha, _ = _write_v4_jsonl(
            base_jsonl=train_base,
            out_jsonl=train_v4_path,
            base_count=len(existing_train),
            new_rows=train_new,
        )
        va_v4_sha, _ = _write_v4_jsonl(
            base_jsonl=val_base,
            out_jsonl=val_v4_path,
            base_count=len(existing_val),
            new_rows=val_new,
        )
        assert sha256_file(train_base) == train_base_sha_before, "train_v3.jsonl SHA changed!"
        assert sha256_file(val_base) == val_base_sha_before, "val_v3.jsonl SHA changed!"
        assert train_v4_path.read_bytes()[: train_base.stat().st_size] == train_base.read_bytes(), "train_v4 prefix mismatch!"
        assert val_v4_path.read_bytes()[: val_base.stat().st_size] == val_base.read_bytes(), "val_v4 prefix mismatch!"
        prefix_verified = True

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "version": "v4_dino_search_keys_aug",
        "smoke": bool(args.smoke),
        "out_root": str(out_root),
        "base_prefix_byte_exact": prefix_verified,
        "audit": audit,
        "train_v3_sha256": train_base_sha_before,
        "val_v3_sha256": val_base_sha_before,
        "train_v4_sha256": tr_v4_sha,
        "val_v4_sha256": va_v4_sha,
        "train_v4": _summarize_split(existing_train, train_new),
        "val_v4": _summarize_split(existing_val, val_new),
    }
    summary_path = out_steps_dir / "v4_aug_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
