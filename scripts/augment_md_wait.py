#!/usr/bin/env python3
"""Generate additive zero-shortcut, zero-leakage WAIT episodes and build train_v2/val_v2.jsonl (CPU-only).

Preserves data/unjev/md/steps/{train,val}.jsonl 100% untouched AND writes
steps/{train_v2,val_v2}.jsonl with byte-identical prefixes (`0..94,020` and `0..3,073`)
so `extract_sm_qkv_cache.py --append-from` reuses the existing 107.56 GiB + 3.51 GiB
QKV caches with ZERO bytes copied!
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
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
    MD_WEB_THEMES,
    MD_WIDTH,
    horizon_bucket,
)
from unjev.md_env.wait_apps import (
    WAIT_SEED_BASES,
    WaitAction,
    make_md_wait_app,
)
from unjev.sm_data.integrity import sha256_file
from unjev.vlm.visual101m import compute_instruction_span

_EXTRA_DINO_RE = re.compile(
    r"(?<![a-z])(dino|cactus|cacti|t-rex|trex|runner|jump)(?![a-z])",
    re.IGNORECASE,
)

# Strict anti-shortcut regex checked on BOTH instructions AND rendered HTML!
_SHORTCUT_RE = re.compile(
    r"(?<![a-z])(wait|waiting|awaiting|hold\s+off|hold|pause|paused|idle|standby|noop|no-op|do\s+nothing|trigger\s+now|please\s+wait|directive|recommended)(?![a-z])",
    re.IGNORECASE,
)


def _build_specs(
    *,
    split: str,
    n_orb: int,
    n_conveyor: int,
    n_async: int,
) -> list[dict[str, Any]]:
    base = WAIT_SEED_BASES[split]
    specs: list[dict[str, Any]] = []
    out_split = f"{split}_v2"

    for i in range(int(n_orb)):
        seed = base + i
        specs.append(
            {
                "episode_id": f"md_{split}_wait2_orb_{i:05d}",
                "split": out_split,
                "img_subdir": split,
                "pillar": "pillar3_game",
                "task_family": "md_gate_reflex_wait",
                "theme": None,
                "seed": seed,
            }
        )
    for i in range(int(n_conveyor)):
        seed = base + 200_000 + i
        specs.append(
            {
                "episode_id": f"md_{split}_wait2_conv_{i:05d}",
                "split": out_split,
                "img_subdir": split,
                "pillar": "pillar3_game",
                "task_family": "md_conveyor_gate",
                "theme": None,
                "seed": seed,
            }
        )
    for i in range(int(n_async)):
        seed = base + 400_000 + i
        theme = MD_WEB_THEMES[i % len(MD_WEB_THEMES)]
        specs.append(
            {
                "episode_id": f"md_{split}_wait2_async_{i:05d}",
                "split": out_split,
                "img_subdir": split,
                "pillar": "pillar2_web",
                "task_family": "md_async_workflow",
                "theme": theme,
                "seed": seed,
            }
        )
    return specs


def _prev_actions_dicts(history: list[WaitAction], max_len: int = MD_PREV_ACTIONS_LEN) -> list[dict[str, Any]]:
    if not history:
        return []
    return [a.to_dict() for a in reversed(history[-max_len:])]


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
        page.goto("about:blank", wait_until="load")

        for sd in spec_dicts:
            app = make_md_wait_app(sd["task_family"], seed=int(sd["seed"]), theme=sd["theme"])
            ep_id = str(sd["episode_id"])
            img_subdir = str(sd["img_subdir"])
            img_dir = out_root / "images" / "wait_aug" / img_subdir
            img_dir.mkdir(parents=True, exist_ok=True)

            if _SHORTCUT_RE.search(app.instruction):
                raise RuntimeError(f"Shortcut word found in instruction of {ep_id}: {app.instruction!r}")
            if _FORBIDDEN_TASK_RE.search(app.instruction) or _EXTRA_DINO_RE.search(app.instruction):
                raise RuntimeError(f"Forbidden Arena/dino term in instruction of {ep_id}: {app.instruction!r}")

            ep_rows: list[dict[str, Any]] = []
            action_history: list[WaitAction] = []

            for step_idx in range(max_steps_cap):
                html = app.render_html()
                if _FORBIDDEN_TASK_RE.search(html) or _EXTRA_DINO_RE.search(html):
                    raise RuntimeError(f"Forbidden Arena/dino term found in HTML of {ep_id}")
                if _SHORTCUT_RE.search(html):
                    m = _SHORTCUT_RE.search(html)
                    raise RuntimeError(f"Shortcut word {m.group(0)!r} found in HTML of {ep_id}")

                page.set_content(html, wait_until="load")
                page.evaluate("() => new Promise(r => requestAnimationFrame(() => r()))")
                dom_boxes = _extract_dom_boxes(page, MD_WIDTH, MD_HEIGHT)
                raw_png = page.screenshot(type="png")
                with Image.open(io.BytesIO(raw_png)) as im:
                    rgb = im.convert("RGB")
                    if rgb.size != (MD_WIDTH, MD_HEIGHT):
                        raise RuntimeError(f"Wrong screenshot size {rgb.size} for {ep_id}_s{step_idx:02d}")
                    img_hash = hashlib.sha256(rgb.tobytes()).hexdigest()[:24]
                    rel_path = f"images/wait_aug/{img_subdir}/{ep_id}_s{step_idx:02d}.png"
                    rgb.save(out_root / rel_path, format="PNG", compress_level=1)

                act, valids, req_focus, subtype = app.oracle_step(dom_boxes, compute_instruction_span)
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
                        "meta": {"theme": app.theme, "seed": int(sd["seed"])},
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


def _render_parallel(
    specs: list[dict[str, Any]],
    out_root: Path,
    *,
    workers: int,
    max_steps_cap: int = 24,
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


def _build_holdout_blocklist(md_root: Path, mad_threshold: float = 3.0) -> HoldoutImageBlocklist:
    steps_dir = md_root / "steps"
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
        with Image.open(md_root / rel) as im:
            return compute_image_fingerprints(im)

    bl = HoldoutImageBlocklist(mad_threshold=mad_threshold)
    with ThreadPoolExecutor(max_workers=16) as ex:
        for sha, dh, t16 in ex.map(_fp, sorted(holdout_paths)):
            if sha not in bl.sha_set:
                bl.sha_set.add(sha)
                bl.dhash_set.add(dh)
                bl._thumbs_list.append(t16)
    bl.finalize()
    return bl


def _audit_new_rows(
    *,
    md_root: Path,
    blocklist: HoldoutImageBlocklist,
    train_new: list[dict[str, Any]],
    val_new: list[dict[str, Any]],
    existing_train_rows: list[dict[str, Any]],
    existing_val_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    errors: list[str] = []

    new_paths = sorted({str(r["image_path"]) for r in train_new + val_new})

    def _check_img(rel: str) -> tuple[str, bool, bool, str]:
        p = md_root / rel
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
    with ThreadPoolExecutor(max_workers=16) as ex:
        for rel, exists, dim_ok, reason in ex.map(_check_img, new_paths):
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
    bad_focus_before_type = 0
    non_mixed_wait_eps = 0

    for label, rows in (("train_v2_new", train_new), ("val_v2_new", val_new)):
        by_ep: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_ep.setdefault(str(r["episode_id"]), []).append(r)
        for ep_id, ep_rows in by_ep.items():
            ep_rows.sort(key=lambda x: int(x["step_idx"]))
            h_len = len(ep_rows)
            h_bkt = horizon_bucket(h_len)
            instrs = {str(r["instruction"]) for r in ep_rows}
            ep_types = {str(r["action"]["type"]) for r in ep_rows}
            if len(instrs) != 1 or ("wait" not in ep_types) or len(ep_types) < 2:
                non_mixed_wait_eps += 1
            hist: list[dict[str, Any]] = []
            for idx, r in enumerate(ep_rows):
                if int(r["step_idx"]) != idx or int(r["horizon_len"]) != h_len or str(r["horizon_bucket"]) != h_bkt:
                    bad_horizons += 1
                expected_prev = list(reversed(hist[-MD_PREV_ACTIONS_LEN:]))
                if r.get("prev_actions") != expected_prev:
                    bad_prev += 1
                act = r["action"]
                if act["type"] == "type":
                    s0, s1 = int(act.get("span_start", 0)), int(act.get("span_end", 0))
                    if s0 <= 0 or s1 < s0:
                        bad_spans += 1
                    if idx == 0 or not ep_rows[idx - 1].get("requires_focus_click", False):
                        bad_focus_before_type += 1
                if (
                    _FORBIDDEN_TASK_RE.search(str(r.get("task_family", "")))
                    or _FORBIDDEN_TASK_RE.search(str(r.get("instruction", "")))
                    or _EXTRA_DINO_RE.search(str(r.get("task_family", "")))
                    or _EXTRA_DINO_RE.search(str(r.get("instruction", "")))
                ):
                    forbidden_hits += 1
                if _SHORTCUT_RE.search(str(r.get("instruction", ""))):
                    shortcut_instr_hits += 1
                hist.append(act)

    checks = {
        "missing_imgs": missing_imgs,
        "wrong_dim_imgs": wrong_dim,
        "holdout_sha_collisions": sha_coll,
        "holdout_dhash_or_mad_collisions": mad_coll,
        "train_val_episode_overlap": len(ep_overlap),
        "train_val_image_hash_overlap": len(hash_overlap),
        "bad_type_spans": bad_spans,
        "bad_focus_before_type": bad_focus_before_type,
        "bad_prev_actions": bad_prev,
        "bad_horizons": bad_horizons,
        "forbidden_arena_or_dino_rows": forbidden_hits,
        "shortcut_instruction_rows": shortcut_instr_hits,
        "non_mixed_wait_episodes": non_mixed_wait_eps,
    }
    for k, v in checks.items():
        if v > 0:
            errors.append(f"{k}={v}")
    return {"passed": len(errors) == 0, "errors": errors, "checks": checks}


def _write_v2_jsonl(
    *,
    base_jsonl: Path,
    out_jsonl: Path,
    base_count: int,
    new_rows: list[dict[str, Any]],
) -> tuple[str, int]:
    """Write out_jsonl with EXACT raw-byte prefix of base_jsonl + appended new_rows."""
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Augment data/unjev/md with zero-shortcut WAIT episodes (train_v2 / val_v2).")
    p.add_argument("--md-root", type=Path, default=Path("data/unjev/md"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--train-orb", type=int, default=250)
    p.add_argument("--train-conveyor", type=int, default=240)
    p.add_argument("--train-async", type=int, default=310)
    p.add_argument("--val-orb", type=int, default=11)
    p.add_argument("--val-conveyor", type=int, default=11)
    p.add_argument("--val-async", type=int, default=14)
    p.add_argument("--mad-threshold", type=float, default=3.0)
    p.add_argument("--clean-images", action="store_true", help="Remove existing images/wait_aug before rendering.")
    p.add_argument("--dry-run", action="store_true", help="Simulate state machines & regex checks without Chromium rendering.")
    return p.parse_args(argv)


def _dry_run_counts(specs: list[dict[str, Any]], label: str) -> None:
    dummy_boxes = {
        "btn_pulse": (0.6, 0.7, 0.85, 0.8),
        "btn_trigger": (0.6, 0.8, 0.85, 0.9),
        "btn_start": (0.6, 0.7, 0.85, 0.8),
        "btn_confirm": (0.6, 0.7, 0.85, 0.8),
        "input_tag": (0.2, 0.4, 0.7, 0.5),
        "input_ref": (0.2, 0.4, 0.7, 0.5),
        "opt_0": (0.2, 0.3, 0.8, 0.4),
        "opt_1": (0.2, 0.42, 0.8, 0.52),
        "opt_2": (0.2, 0.54, 0.8, 0.64),
    }
    atypes = Counter()
    fams = Counter()
    wait_by_fam = Counter()
    total = 0
    for sd in specs:
        app = make_md_wait_app(sd["task_family"], seed=int(sd["seed"]), theme=sd["theme"])
        m_i = _SHORTCUT_RE.search(app.instruction)
        assert not m_i, f"Shortcut word {m_i.group(0)!r} in instruction: {app.instruction!r}"
        assert not _FORBIDDEN_TASK_RE.search(app.instruction) and not _EXTRA_DINO_RE.search(app.instruction)
        for _ in range(24):
            html = app.render_html()
            m_h = _SHORTCUT_RE.search(html)
            assert not m_h, f"Shortcut word {m_h.group(0)!r} in HTML of {sd}"
            assert not _FORBIDDEN_TASK_RE.search(html) and not _EXTRA_DINO_RE.search(html), f"Forbidden text in {sd}"
            act, valids, _, _ = app.oracle_step(dummy_boxes, compute_instruction_span)
            atypes[act.type] += 1
            fams[app.family] += 1
            if act.type == "wait":
                wait_by_fam[app.family] += 1
            total += 1
            hit_uid = valids[0]["mode_id"] if act.type == "click" else ""
            app.apply(act, hit_uid)
            if app.done or act.type == "done":
                break
    print(f"[dry-run:{label}] eps={len(specs)} rows={total} action_types={dict(atypes)} fams={dict(fams)} wait_by_fam={dict(wait_by_fam)}")


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args = parse_args(argv)
    t0 = time.time()
    md_root = args.md_root.resolve()
    steps_dir = md_root / "steps"

    train_specs = _build_specs(
        split="train",
        n_orb=args.train_orb,
        n_conveyor=args.train_conveyor,
        n_async=args.train_async,
    )
    val_specs = _build_specs(
        split="val",
        n_orb=args.val_orb,
        n_conveyor=args.val_conveyor,
        n_async=args.val_async,
    )

    if args.dry_run:
        _dry_run_counts(train_specs, "train_v2_new")
        _dry_run_counts(val_specs, "val_v2_new")
        return 0

    wait_img_root = md_root / "images" / "wait_aug"
    if args.clean_images and wait_img_root.exists():
        print(f"[wait-aug] Cleaning stale {wait_img_root}...", flush=True)
        shutil.rmtree(wait_img_root)

    train_base = steps_dir / "train.jsonl"
    val_base = steps_dir / "val.jsonl"
    train_base_sha_before = sha256_file(train_base)
    val_base_sha_before = sha256_file(val_base)

    existing_train = [json.loads(ln) for ln in train_base.read_text(encoding="utf-8").splitlines() if ln.strip()]
    existing_val = [json.loads(ln) for ln in val_base.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(
        f"[wait-aug] Loaded untouched prefixes: train={len(existing_train)} ({train_base_sha_before[:12]}), "
        f"val={len(existing_val)} ({val_base_sha_before[:12]})",
        flush=True,
    )

    print("[wait-aug] Building 5-holdout SHA-256 + dHash + MAD<3.0 blocklist...", flush=True)
    blocklist = _build_holdout_blocklist(md_root, mad_threshold=args.mad_threshold)
    print(f"[wait-aug] Blocklist ready: {len(blocklist)} unique holdout images.", flush=True)

    print(
        f"[wait-aug] Rendering {len(train_specs)} train_v2 + {len(val_specs)} val_v2 zero-shortcut WAIT episodes "
        f"across {args.workers} CPU Chromium workers...",
        flush=True,
    )
    t_ren = time.time()
    train_new = _render_parallel(train_specs, md_root, workers=args.workers)
    val_new = _render_parallel(val_specs, md_root, workers=args.workers)
    print(
        f"[wait-aug] Rendered train_new={len(train_new)} rows, val_new={len(val_new)} rows in {time.time() - t_ren:.1f}s",
        flush=True,
    )

    print("[wait-aug] Auditing zero-shortcut, zero-leakage, disjoint hashes, spans, and causal prev_actions...", flush=True)
    audit = _audit_new_rows(
        md_root=md_root,
        blocklist=blocklist,
        train_new=train_new,
        val_new=val_new,
        existing_train_rows=existing_train,
        existing_val_rows=existing_val,
    )
    if not audit["passed"]:
        raise RuntimeError(f"WAIT augmentation integrity audit FAILED: {audit['errors']}")

    train_v2_path = steps_dir / "train_v2.jsonl"
    val_v2_path = steps_dir / "val_v2.jsonl"
    tr_v2_sha, tr_v2_total = _write_v2_jsonl(
        base_jsonl=train_base,
        out_jsonl=train_v2_path,
        base_count=len(existing_train),
        new_rows=train_new,
    )
    va_v2_sha, va_v2_total = _write_v2_jsonl(
        base_jsonl=val_base,
        out_jsonl=val_v2_path,
        base_count=len(existing_val),
        new_rows=val_new,
    )

    assert sha256_file(train_base) == train_base_sha_before, "train.jsonl SHA changed!"
    assert sha256_file(val_base) == val_base_sha_before, "val.jsonl SHA changed!"
    assert train_v2_path.read_bytes()[: train_base.stat().st_size] == train_base.read_bytes(), "train_v2 prefix mismatch!"
    assert val_v2_path.read_bytes()[: val_base.stat().st_size] == val_base.read_bytes(), "val_v2 prefix mismatch!"

    def _stats(base_rows: list[dict[str, Any]], add_rows: list[dict[str, Any]]) -> dict[str, Any]:
        all_rows = base_rows + add_rows
        at_add = Counter(r["action"]["type"] for r in add_rows)
        at_all = Counter(r["action"]["type"] for r in all_rows)
        fam_add = Counter(r["task_family"] for r in add_rows)
        wait_by_fam = Counter(r["task_family"] for r in add_rows if r["action"]["type"] == "wait")
        return {
            "base_rows": len(base_rows),
            "appended_rows": len(add_rows),
            "total_rows": len(all_rows),
            "appended_wait_rows": int(at_add["wait"]),
            "overall_wait_pct": round(100.0 * at_all["wait"] / float(max(1, len(all_rows))), 3),
            "appended_action_types": dict(sorted(at_add.items())),
            "overall_action_types": dict(sorted(at_all.items())),
            "appended_families": dict(sorted(fam_add.items())),
            "wait_by_family": dict(sorted(wait_by_fam.items())),
        }

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "version": "wait_aug_v2_zero_shortcut",
        "audit": audit,
        "train_base_sha256": train_base_sha_before,
        "val_base_sha256": val_base_sha_before,
        "train_v2_sha256": tr_v2_sha,
        "val_v2_sha256": va_v2_sha,
        "train_v2": _stats(existing_train, train_new),
        "val_v2": _stats(existing_val, val_new),
    }
    summary_path = steps_dir / "wait_aug_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
