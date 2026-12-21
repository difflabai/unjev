#!/usr/bin/env python3
"""Capture high-clarity visual assets on GPU 0 for the unjev meetup demo video.

Produces two structured asset bundles under `--out-dir` (default: `runs/demo_video/captures`):
  1. `chromium/`: Live headless Chromium episodes executed by `wait-v6 @ step-40000`
     (`K=16 argmaxD`, retina 2x `1280x768` raw PNGs + annotated overlays + preview MP4s +
     per-step JSON with full 16-particle clouds & D scores), covering diverse strict-pass
     tasks (`web_settings_multi`, `web_search_enter` [in_dist + ood_both], `web_scroll_click`,
     `web_modal_dialog`, `web_form_submit` [ood_both/in_dist]) plus instructive real failures.
  2. `screenspot_k16/`: Zero-shot `ScreenSpot-v2` `K=16` ParticleGAN grounding showcases
     evaluated on `wait-v5 @ step-35000` (EXACT same seed/protocol as audited Step 3.2),
     including `K=16 argmaxD` rescues where the Discriminator corrects a missed `K=1` sample,
     saving untouched original PNGs + annotated previews + full 16-particle JSON metadata.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

# Ensure repo scripts/ is importable for reusing audited eval_sm_holdout helpers
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_sm_holdout as esh  # noqa: E402
from unjev.hndl_models.history import encode_prev_actions_from_rows  # noqa: E402
from unjev.sm_bridge.data import encode_sm_row_id, render_sm_overlay_image  # noqa: E402
from unjev.sm_bridge.evaluation import score_sm_action  # noqa: E402
from unjev.sm_env.browser_env import PlaywrightBrowserEnv  # noqa: E402
from unjev.sm_env.schema import SmEpisodeSpec  # noqa: E402
from unjev.sm_models.action_codec import SmAction, decode_sm_action_objects  # noqa: E402
from unjev.vlm.qkv_encoder import (  # noqa: E402
    JevQKVLookup,
    clear_qkv_cache_stores,
    get_shared_qkv_encoder,
)


class HiDpiCaptureBrowserEnv(PlaywrightBrowserEnv):
    """Exact 640x384 CSS viewport rendered at 2x HiDPI (1280x768) for crisp 1080p compositing."""

    def __init__(self, width: int = 640, height: int = 384, scale_factor: int = 2) -> None:
        super().__init__(width=width, height=height)
        self.scale_factor = int(scale_factor)

    def start(self) -> "HiDpiCaptureBrowserEnv":
        if self._page is not None:
            return self
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=True,
            args=["--disable-gpu", "--no-sandbox", "--disable-dev-shm-usage"],
        )
        self._context = self._browser.new_context(
            viewport={"width": self.width, "height": self.height},
            device_scale_factor=self.scale_factor,
        )
        self._page = self._context.new_page()
        return self


def _action_to_dict(a: SmAction, d_score: float | None = None, idx: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": a.type,
        "x": round(float(a.x), 5),
        "y": round(float(a.y), 5),
        "scroll_dy": round(float(a.scroll_dy), 4),
        "key": a.key if a.type == "key" else "<NONE>",
        "text": a.text if a.type == "type" else "",
        "span_start": int(a.span_start),
        "span_end": int(a.span_end),
        "canonical_str": a.canonical_str(),
    }
    if d_score is not None:
        out["d_score"] = round(float(d_score), 5)
    if idx is not None:
        out["idx"] = int(idx)
    return out


def _render_preview_mp4(frame_paths: list[Path], out_mp4: Path, sec_per_step: float = 1.0) -> None:
    if not frame_paths:
        return
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    concat_txt = out_mp4.parent / "_concat.txt"
    lines: list[str] = []
    for p in frame_paths:
        lines.append(f"file '{p.resolve()}'")
        lines.append(f"duration {sec_per_step:.3f}")
    lines.append(f"file '{frame_paths[-1].resolve()}'")
    concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-vf",
                "fps=30,pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
        )
    finally:
        concat_txt.unlink(missing_ok=True)


def capture_live_chromium_episodes(
    *,
    run_dir: Path,
    checkpoint: str,
    data_root: Path,
    out_dir: Path,
    device: torch.device,
    n_particles: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Capture curated live Chromium wins (diverse families + OOD) and instructive failures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = data_root / "episodes" / "browser_holdout.jsonl"
    episodes: list[SmEpisodeSpec] = []
    with episodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                episodes.append(SmEpisodeSpec.from_dict(json.loads(line)))

    ckpt_path = esh.resolve_checkpoint_path(run_dir, checkpoint)
    generator, prior, critic, meta = esh.load_sm_checkpoint(ckpt_path, device)
    model_id = str(meta["inferred_model_id"])
    encoder = get_shared_qkv_encoder(model_id=model_id, device=device, local_files_only=True)
    policy = esh.UnjevSmAgentPolicy(
        generator,
        prior,
        encoder,
        critic=critic,
        is_qkv=True,
        device=device,
        seed=seed,
    )

    # Target slots: 6 diverse strict wins + 2 instructive real failures
    # Each slot: (slot_name, match_fn)
    # match_fn(ep, strict, goal, steps_taken, step_types) -> bool
    win_slots: list[tuple[str, Any]] = [
        (
            "win_settings_multi",
            lambda ep, st, gl, n, types: st and ep.task_family == "web_settings_multi" and n >= 3,
        ),
        (
            "win_search_enter_indist",
            lambda ep, st, gl, n, types: st
            and ep.task_family == "web_search_enter"
            and ep.holdout_bucket in ("in_dist", "ood_visual")
            and "type" in types
            and "key" in types,
        ),
        (
            "win_search_enter_ood_both",
            lambda ep, st, gl, n, types: st
            and ep.task_family == "web_search_enter"
            and ep.holdout_bucket == "ood_both"
            and "type" in types
            and "key" in types,
        ),
        (
            "win_scroll_click",
            lambda ep, st, gl, n, types: st
            and ep.task_family == "web_scroll_click"
            and "scroll" in types
            and "click" in types,
        ),
        (
            "win_modal_dialog",
            lambda ep, st, gl, n, types: st
            and ep.task_family == "web_modal_dialog"
            and n >= 3,
        ),
        (
            "win_form_submit_ood",
            lambda ep, st, gl, n, types: st
            and ep.task_family == "web_form_submit"
            and ep.holdout_bucket == "ood_both"
            and "type" in types,
        ),
    ]
    # Fallback for win_form_submit if ood_both doesn't strict-pass early
    fallback_form_win_slot = (
        "win_form_submit_any",
        lambda ep, st, gl, n, types: st and ep.task_family == "web_form_submit" and "type" in types,
    )
    fail_slots: list[tuple[str, Any]] = [
        (
            "fail_goal_no_done_form",
            lambda ep, st, gl, n, types: (not st)
            and gl
            and ep.task_family == "web_form_submit",
        ),
        (
            "fail_modal_or_minesweeper",
            lambda ep, st, gl, n, types: (not st)
            and (not gl)
            and ep.task_family in ("web_modal_dialog", "web_form_submit")
            and n >= 5,
        ),
    ]

    # Build a stratified episode traversal order so every family & bucket gets tested quickly
    by_fb: dict[tuple[str, str], list[SmEpisodeSpec]] = {}
    for ep in episodes:
        by_fb.setdefault((ep.task_family, ep.holdout_bucket), []).append(ep)
    priority_order = [
        ("web_settings_multi", "ood_visual"),
        ("web_settings_multi", "in_dist"),
        ("web_search_enter", "in_dist"),
        ("web_search_enter", "ood_both"),
        ("web_scroll_click", "in_dist"),
        ("web_scroll_click", "ood_visual"),
        ("web_modal_dialog", "in_dist"),
        ("web_modal_dialog", "ood_visual"),
        ("web_form_submit", "ood_both"),
        ("web_form_submit", "ood_visual"),
        ("web_form_submit", "in_dist"),
    ]
    ordered_eps: list[SmEpisodeSpec] = []
    max_bucket_len = max(len(v) for v in by_fb.values())
    for r_idx in range(max_bucket_len):
        for key in priority_order:
            lst = by_fb.get(key, [])
            if r_idx < len(lst):
                ordered_eps.append(lst[r_idx])

    captured: dict[str, dict[str, Any]] = {}
    form_any_backup: tuple[SmEpisodeSpec, dict[str, Any], list[tuple[Image.Image, Image.Image]], Image.Image] | None = None

    def _all_done() -> bool:
        need = {name for name, _ in win_slots} | {name for name, _ in fail_slots}
        return need.issubset(captured.keys())

    def _save_episode(
        slot_name: str,
        ep: SmEpisodeSpec,
        rec: dict[str, Any],
        step_imgs: list[tuple[Image.Image, Image.Image]],
        final_raw: Image.Image,
    ) -> dict[str, Any]:
        ep_dir = out_dir / slot_name
        if ep_dir.exists():
            shutil.rmtree(ep_dir)
        ep_dir.mkdir(parents=True, exist_ok=True)
        raw_paths: list[Path] = []
        ann_paths: list[Path] = []
        for s_idx, (raw_im, ann_im) in enumerate(step_imgs):
            rp = ep_dir / f"raw_step_{s_idx:02d}.png"
            ap = ep_dir / f"annotated_step_{s_idx:02d}.png"
            raw_im.save(rp)
            ann_im.save(ap)
            raw_paths.append(rp)
            ann_paths.append(ap)
            rec["steps"][s_idx]["before_raw_png"] = str(rp)
            rec["steps"][s_idx]["annotated_png"] = str(ap)
        final_p = ep_dir / "raw_final.png"
        final_raw.save(final_p)
        raw_paths.append(final_p)
        for s_idx in range(len(step_imgs)):
            rec["steps"][s_idx]["after_raw_png"] = str(raw_paths[s_idx + 1])

        raw_mp4 = ep_dir / "raw_clip.mp4"
        ann_mp4 = ep_dir / "annotated_clip.mp4"
        _render_preview_mp4(raw_paths, raw_mp4, sec_per_step=1.0)
        # Render annotated final frame at 960x576 with crisp outcome banner
        final_ann = final_raw.convert("RGB").resize((960, 576), Image.Resampling.LANCZOS)
        fdraw = ImageDraw.Draw(final_ann)
        banner_col = (16, 185, 129) if rec["strict_completed"] else ((245, 158, 11) if rec["goal_reached"] else (239, 68, 68))
        fdraw.rectangle([0, 0, 960, 32], fill=(15, 23, 42))
        fdraw.rectangle([0, 29, 960, 32], fill=banner_col)
        fdraw.text(
            (12, 8),
            f"FINAL [{rec['outcome_label']}] {ep.task_family} / {ep.holdout_bucket} ({rec['steps_taken']} steps)",
            fill=(248, 250, 252),
        )
        final_ann_p = ep_dir / "annotated_final.png"
        final_ann.save(final_ann_p)
        _render_preview_mp4(ann_paths + [final_ann_p], ann_mp4, sec_per_step=1.0)

        rec["slot_name"] = slot_name
        rec["raw_final_png"] = str(final_p)
        rec["annotated_final_png"] = str(final_ann_p)
        rec["raw_clip_mp4"] = str(raw_mp4)
        rec["annotated_clip_mp4"] = str(ann_mp4)
        ep_json = ep_dir / "episode.json"
        ep_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(
            f"[chromium] SAVED {slot_name:26s} | {ep.episode_id} ({ep.task_family}/{ep.holdout_bucket}/{ep.theme}) "
            f"| {rec['outcome_label']} | steps={rec['steps_taken']} | seq={[s['action']['type'] for s in rec['steps']]}"
        )
        return rec

    tested = 0
    with HiDpiCaptureBrowserEnv(width=640, height=384, scale_factor=2) as env:
        for ep in ordered_eps:
            if _all_done():
                break
            # Skip families where all relevant slots are already satisfied
            remaining_win = [s for s in win_slots if s[0] not in captured]
            remaining_fail = [s for s in fail_slots if s[0] not in captured]
            fam_needed = False
            for name, _ in remaining_win:
                if ep.task_family.replace("web_", "") in name:
                    fam_needed = True
            for name, _ in remaining_fail:
                if "form" in name and ep.task_family == "web_form_submit":
                    fam_needed = True
                if "modal" in name and ep.task_family in ("web_modal_dialog", "web_form_submit"):
                    fam_needed = True
            if not fam_needed:
                continue

            tested += 1
            raw_img, dom_state = env.reset(ep)
            policy.reset_episode()
            max_steps = max(8, int(ep.optimal_steps) + 4)
            goal_reached = bool(dom_state.get("goal_met", False))
            strict_completed = False
            mine_hit = False
            step_records: list[dict[str, Any]] = []
            step_imgs: list[tuple[Image.Image, Image.Image]] = []

            for t in range(max_steps):
                valids = env.get_valid_actions(ep)
                model_img = raw_img.resize((640, 384), Image.Resampling.LANCZOS)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                out = policy(model_img, ep.instruction, n_particles=n_particles)
                torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                assert isinstance(out, tuple)
                cand_actions, cand_scores = out
                best_idx = int(np.argmax(cand_scores))
                pred = cand_actions[best_idx]

                ann_img = render_sm_overlay_image(
                    model_img,
                    instruction=ep.instruction,
                    pred_action=pred,
                    valid_actions=[v.to_dict() for v in valids],
                    cloud_actions=cand_actions,
                    output_width=960,
                    output_height=576,
                    title=f"t={t} [{ep.task_family}/{ep.holdout_bucket}/{ep.theme}] {ep.instruction}",
                )
                step_imgs.append((raw_img.copy(), ann_img))

                next_raw, next_dom, info = env.step(esh._to_env_action(pred))
                policy.record_action(pred)
                if info.get("goal_satisfied", False) or next_dom.get("goal_met", False):
                    goal_reached = True
                if info.get("event") == "mine_hit" or next_dom.get("failed", False):
                    mine_hit = True

                step_records.append(
                    {
                        "step_idx": t,
                        "latency_ms": round(dt_ms, 2),
                        "action": _action_to_dict(pred, d_score=cand_scores[best_idx], idx=best_idx),
                        "winner_idx": best_idx,
                        "k1_action": _action_to_dict(cand_actions[0], d_score=cand_scores[0], idx=0),
                        "k16_particles": [
                            _action_to_dict(a, d_score=sc, idx=i)
                            for i, (a, sc) in enumerate(zip(cand_actions, cand_scores))
                        ],
                        "dom_goal_met_after": bool(next_dom.get("goal_met", False)),
                        "info_event": str(info.get("event", "")),
                        "info_goal_satisfied": bool(info.get("goal_satisfied", False)),
                        "valid_actions": [v.to_dict() for v in valids],
                    }
                )
                raw_img = next_raw
                dom_state = next_dom
                if pred.type == "done":
                    strict_completed = bool(info.get("goal_satisfied", False))
                    break
                if info.get("terminated", False):
                    break

            outcome_label = (
                "STRICT_PASS"
                if strict_completed
                else ("GOAL_ONLY_NO_DONE" if goal_reached else "FAIL")
            )
            step_types = [s["action"]["type"] for s in step_records]
            rec = {
                "checkpoint_label": f"wait-v6 @ step-{meta['step']}",
                "run_dir": str(run_dir),
                "checkpoint_path": str(ckpt_path),
                "model_id": model_id,
                "n_particles": n_particles,
                "rerank_critic": True,
                "episode_id": ep.episode_id,
                "task_family": ep.task_family,
                "holdout_bucket": ep.holdout_bucket,
                "theme": ep.theme,
                "instruction": ep.instruction,
                "optimal_steps": int(ep.optimal_steps),
                "steps_taken": len(step_records),
                "goal_reached": goal_reached,
                "strict_completed": strict_completed,
                "mine_hit": mine_hit,
                "outcome_label": outcome_label,
                "viewport_size": [640, 384],
                "screenshot_size": [raw_img.width, raw_img.height],
                "steps": step_records,
            }

            matched_slot: str | None = None
            for slot_name, fn in win_slots + fail_slots:
                if slot_name not in captured and fn(ep, strict_completed, goal_reached, len(step_records), step_types):
                    matched_slot = slot_name
                    break
            if matched_slot is not None:
                captured[matched_slot] = _save_episode(matched_slot, ep, rec, step_imgs, raw_img)
            elif (
                "win_form_submit_ood" not in captured
                and form_any_backup is None
                and fallback_form_win_slot[1](ep, strict_completed, goal_reached, len(step_records), step_types)
            ):
                form_any_backup = (ep, rec, step_imgs, raw_img.copy())

            if tested >= 70 and len(captured) >= 6:
                break

    if "win_form_submit_ood" not in captured and form_any_backup is not None:
        ep_b, rec_b, imgs_b, fin_b = form_any_backup
        captured["win_form_submit"] = _save_episode("win_form_submit", ep_b, rec_b, imgs_b, fin_b)

    manifest = {
        "bundle": "chromium_live_captures",
        "checkpoint_label": f"wait-v6 @ step-{meta['step']}",
        "checkpoint_path": str(ckpt_path),
        "model_id": model_id,
        "n_particles": n_particles,
        "episodes_tested": tested,
        "episodes_captured": len(captured),
        "episodes": captured,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Release GPU memory cleanly before Part B
    del policy, generator, prior, critic
    gc.collect()
    torch.cuda.empty_cache()
    return manifest


def _draw_screenspot_preview(
    raw_img: Image.Image,
    *,
    gt_bbox_norm: list[float],
    particles: list[dict[str, Any]],
    k1_idx: int,
    winner_idx: int,
    title: str,
) -> Image.Image:
    im = raw_img.convert("RGB").copy()
    w, h = im.size
    draw = ImageDraw.Draw(im)

    # GT bounding box (emerald)
    gx0, gy0, gx1, gy1 = gt_bbox_norm
    draw.rectangle([gx0 * w, gy0 * h, gx1 * w, gy1 * h], outline=(16, 185, 129), width=3)

    # K=16 particles (amber/cyan circles scaled by normalized D rank)
    scores = [p["d_score"] for p in particles]
    s_min, s_max = min(scores), max(scores)
    denom = max(1e-6, s_max - s_min)
    for p in particles:
        px, py = p["x"] * w, p["y"] * h
        t = (p["d_score"] - s_min) / denom
        r = 5
        col = (int(245 - 190 * t), int(158 + 70 * t), int(11 + 220 * t))
        draw.ellipse([px - r, py - r, px + r, py + r], fill=col, outline=(15, 23, 42), width=1)

    # K=1 marker (red X)
    p0 = particles[k1_idx]
    x0, y0 = p0["x"] * w, p0["y"] * h
    draw.line([x0 - 8, y0 - 8, x0 + 8, y0 + 8], fill=(239, 68, 68), width=3)
    draw.line([x0 - 8, y0 + 8, x0 + 8, y0 - 8], fill=(239, 68, 68), width=3)

    # argmax D winner (bright cyan double bullseye)
    pw = particles[winner_idx]
    xw, yw = pw["x"] * w, pw["y"] * h
    draw.ellipse([xw - 13, yw - 13, xw + 13, yw + 13], outline=(34, 211, 238), width=3)
    draw.ellipse([xw - 5, yw - 5, xw + 5, yw + 5], fill=(34, 211, 238), outline=(15, 23, 42), width=2)

    # Top banner
    draw.rectangle([0, 0, w, 28], fill=(15, 23, 42))
    draw.text((10, 7), title[:115], fill=(248, 250, 252))
    return im


def capture_screenspot_k16_showcases(
    *,
    run_dir: Path,
    checkpoint: str,
    data_root: Path,
    out_dir: Path,
    device: torch.device,
    n_particles: int = 16,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Run wait-v5 @ 35k on cached ScreenSpot-v2 (exact audited protocol) and curate 6 diverse K=16 showcases."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = esh.resolve_checkpoint_path(run_dir, checkpoint)
    generator, prior, critic, meta = esh.load_sm_checkpoint(ckpt_path, device)
    assert critic is not None, "Critic required for K=16 argmax D showcase"
    cache_tag = str(meta["cache_tag"])
    rows = esh._load_step_rows(data_root, "screenspot_v2")

    lookup = JevQKVLookup(
        cache_dir=str(data_root / "cache"),
        tag=cache_tag,
        split="auto",
        resident_on_cuda=False,
        resident_on_cpu=False,
        verify_sha256=True,
    )
    history_len = max(int(getattr(generator, "history_len", 0)), int(getattr(critic, "history_len", 0)))
    num_action_types = int(getattr(generator, "num_action_types", 6))

    rng = torch.Generator(device=device).manual_seed(int(seed))
    global_ids = torch.tensor(
        [encode_sm_row_id("screenspot_v2", int(r["row_id"])) for r in rows],
        dtype=torch.long,
        device=device,
    )

    candidates: list[dict[str, Any]] = []
    k1_hits = 0
    k16d_hits = 0

    try:
      with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            gids = global_ids[start : start + batch_size]
            sub_rows = rows[start : start + batch_size]
            bsz = int(gids.shape[0])
            feats = lookup(gids)
            if history_len > 0:
                pa, pm = encode_prev_actions_from_rows(
                    sub_rows,
                    history_len=history_len,
                    num_action_types=num_action_types,
                    device=device,
                    dtype=torch.float32,
                )
                feats = {**feats, "prev_actions": pa, "prev_mask": pm}
            z_flat, _ = prior.sample(bsz * n_particles, generator=rng)
            z_bk = z_flat.view(bsz, n_particles, -1)
            act_bk = esh._forward_gen(generator, z_bk, feats, is_qkv=True)
            flat_act = act_bk.reshape(bsz * n_particles, -1)
            scores_bk = esh._forward_crit(
                critic, flat_act, feats, is_qkv=True, repeat_k=n_particles
            ).reshape(bsz, n_particles).float().cpu()

            for i in range(bsz):
                rec = sub_rows[i]
                instr = str(rec.get("instruction", ""))
                mi = feats["txt_mask"][i : i + 1].expand(n_particles, -1)
                cloud = decode_sm_action_objects(
                    act_bk[i],
                    instructions=[instr] * n_particles,
                    txt_mask=mi,
                    unscale_gated_xy=bool(getattr(generator, "gate_unused", True)),
                )
                sc_list = scores_bk[i].tolist()
                best_k = int(torch.argmax(scores_bk[i]).item())
                s0 = score_sm_action(cloud[0], rec)
                sb = score_sm_action(cloud[best_k], rec)
                k1_ok = bool(s0["exact_match"])
                k16_ok = bool(sb["exact_match"])
                k1_hits += int(k1_ok)
                k16d_hits += int(k16_ok)
                if not k16_ok:
                    continue

                va = (rec.get("valid_actions") or [{}])[0]
                bbox = va.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                bx0, by0, bx1, by1 = [float(v) for v in bbox]
                bw, bh = bx1 - bx0, by1 - by0
                # Prefer clean medium/small targets (not gigantic boxes)
                if bw * bh > 0.08 or bw * bh < 0.0004:
                    continue
                click_pts = [(a.x, a.y) for a in cloud if a.type == "click"]
                if len(click_pts) < 12:
                    continue
                arr = np.asarray(click_pts, dtype=np.float64)
                xy_std = float(np.mean(np.std(arr, axis=0)))
                cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                k1_l2 = math.hypot(cloud[0].x - cx, cloud[0].y - cy)
                win_l2 = math.hypot(cloud[best_k].x - cx, cloud[best_k].y - cy)
                in_box_count = sum(
                    1
                    for a in cloud
                    if a.type == "click" and bx0 <= a.x <= bx1 and by0 <= a.y <= by1
                )

                candidates.append(
                    {
                        "rec": rec,
                        "cloud": cloud,
                        "scores": sc_list,
                        "best_k": best_k,
                        "k1_ok": k1_ok,
                        "k16_ok": k16_ok,
                        "rescued": (not k1_ok) and k16_ok,
                        "xy_std": xy_std,
                        "k1_l2": k1_l2,
                        "win_l2": win_l2,
                        "in_box_count": in_box_count,
                        "bbox": [bx0, by0, bx1, by1],
                        "bbox_area": bw * bh,
                    }
                )
    finally:
        del lookup, generator, prior, critic
        clear_qkv_cache_stores()
        gc.collect()
        torch.cuda.empty_cache()

    print(
        f"[screenspot_v2] audited parity check: n={len(rows)} K1={k1_hits/len(rows):.4f} "
        f"K16D={k16d_hits/len(rows):.4f} | filtered hit candidates={len(candidates)} "
        f"(rescues={sum(1 for c in candidates if c['rescued'])})"
    )

    # Curate 6 visually diverse showcases across desktop/web/mobile (icons + text),
    # guaranteeing 3 crisp K=16D rescues + 3 clean high-clarity bullseye hits, all unique images!
    used_imgs: set[str] = set()
    selected: list[tuple[str, dict[str, Any]]] = []

    def _pick(
        label: str,
        *,
        subtypes: tuple[str, ...],
        rescue: bool,
        min_std: float,
        max_std: float = 0.12,
    ) -> None:
        pool = [
            c
            for c in candidates
            if c["rec"]["subtype"] in subtypes
            and c["rescued"] == rescue
            and c["rec"]["image_path"] not in used_imgs
            and min_std <= c["xy_std"] <= max_std
            and 10 <= len(str(c["rec"]["instruction"])) <= 55
            and (not rescue or (c["k1_l2"] >= 0.04 and c["in_box_count"] >= 3))
        ]
        if not pool:
            pool = [
                c
                for c in candidates
                if c["rec"]["subtype"] in subtypes
                and c["rescued"] == rescue
                and c["rec"]["image_path"] not in used_imgs
            ]
        if not pool:
            return
        # Score candidates for crisp visual demonstration: clear cloud spread + tight winner bullseye
        pool.sort(
            key=lambda c: (
                -c["win_l2"] * 4.0
                + min(c["xy_std"], 0.06) * 2.5
                + (min(c["k1_l2"], 0.20) * 1.5 if rescue else 0.0)
            ),
            reverse=True,
        )
        chosen = pool[0]
        used_imgs.add(chosen["rec"]["image_path"])
        selected.append((label, chosen))

    # 3 K=16D Rescues (desktop, web, mobile) + 3 clean hits across icon/text
    _pick("01_rescue_desktop", subtypes=("desktop_icon", "desktop_text"), rescue=True, min_std=0.015)
    _pick("02_rescue_web", subtypes=("web_icon", "web_text"), rescue=True, min_std=0.015)
    _pick("03_rescue_mobile", subtypes=("mobile_icon", "mobile_text"), rescue=True, min_std=0.015)
    _pick("04_hit_desktop_icon", subtypes=("desktop_icon",), rescue=False, min_std=0.006)
    _pick("05_hit_web_text", subtypes=("web_text", "web_icon"), rescue=False, min_std=0.006)
    _pick("06_hit_mobile_icon", subtypes=("mobile_icon", "mobile_text"), rescue=False, min_std=0.006)

    saved_items: list[dict[str, Any]] = []
    for label, c in selected:
        rec = c["rec"]
        img_src = data_root / rec["image_path"]
        raw_im = Image.open(img_src).convert("RGB")
        w, h = raw_im.size
        bx0, by0, bx1, by1 = c["bbox"]

        item_dir = out_dir / f"{label}_{rec['subtype']}"
        if item_dir.exists():
            shutil.rmtree(item_dir)
        item_dir.mkdir(parents=True, exist_ok=True)

        raw_out = item_dir / "raw.png"
        shutil.copy2(img_src, raw_out)

        particles_json: list[dict[str, Any]] = []
        for idx, (a, sc) in enumerate(zip(c["cloud"], c["scores"])):
            in_box = bool(a.type == "click" and bx0 <= a.x <= bx1 and by0 <= a.y <= by1)
            particles_json.append(
                {
                    "idx": idx,
                    "type": a.type,
                    "x": round(float(a.x), 5),
                    "y": round(float(a.y), 5),
                    "px": round(float(a.x) * w, 1),
                    "py": round(float(a.y) * h, 1),
                    "d_score": round(float(sc), 5),
                    "in_bbox": in_box,
                }
            )

        tag = "RESCUE (K=1 MISS -> K=16D HIT)" if c["rescued"] else "BULLSEYE HIT"
        title = f"[wait-v5@35k | {rec['subtype']} | {tag}] \"{rec['instruction']}\""
        prev_im = _draw_screenspot_preview(
            raw_im,
            gt_bbox_norm=c["bbox"],
            particles=particles_json,
            k1_idx=0,
            winner_idx=c["best_k"],
            title=title,
        )
        prev_out = item_dir / "preview.png"
        prev_im.save(prev_out)

        item_meta = {
            "label": label,
            "checkpoint_label": f"wait-v5 @ step-{meta['step']}",
            "checkpoint_path": str(ckpt_path),
            "split": "screenspot_v2",
            "row_id": int(rec["row_id"]),
            "step_id": rec["step_id"],
            "task_family": rec["task_family"],
            "subtype": rec["subtype"],
            "instruction": rec["instruction"],
            "image_size": [w, h],
            "raw_png": str(raw_out),
            "preview_png": str(prev_out),
            "gt_bbox_norm": [round(v, 5) for v in c["bbox"]],
            "gt_bbox_px": [round(bx0 * w, 1), round(by0 * h, 1), round(bx1 * w, 1), round(by1 * h, 1)],
            "k1_idx": 0,
            "k1_in_bbox": bool(c["k1_ok"]),
            "k1_l2": round(float(c["k1_l2"]), 5),
            "winner_idx": int(c["best_k"]),
            "k16d_in_bbox": bool(c["k16_ok"]),
            "k16d_l2": round(float(c["win_l2"]), 5),
            "k16d_rescued_k1": bool(c["rescued"]),
            "k16_in_bbox_count": int(c["in_box_count"]),
            "k16_xy_std": round(float(c["xy_std"]), 5),
            "particles": particles_json,
        }
        (item_dir / "sample.json").write_text(json.dumps(item_meta, indent=2), encoding="utf-8")
        saved_items.append(item_meta)
        print(
            f"[screenspot] SAVED {label:20s} ({rec['subtype']:12s}) | rescue={c['rescued']} | "
            f"std={c['xy_std']:.4f} | in_box={c['in_box_count']}/16 | k1_l2={c['k1_l2']:.3f} -> win_l2={c['win_l2']:.3f} | "
            f"\"{rec['instruction']}\""
        )

    manifest = {
        "bundle": "screenspot_v2_k16_showcases",
        "checkpoint_label": f"wait-v5 @ step-{meta['step']}",
        "checkpoint_path": str(ckpt_path),
        "split": "screenspot_v2",
        "split_total_rows": len(rows),
        "split_k1_exact": round(k1_hits / len(rows), 5),
        "split_k16d_exact": round(k16d_hits / len(rows), 5),
        "samples": saved_items,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture meetup demo video visual assets on GPU 0.")
    ap.add_argument("--data-root", type=Path, default=Path("data/unjev/md"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/demo_video/captures"))
    ap.add_argument(
        "--chromium-run",
        type=Path,
        default=Path("runs/unjev-md-9b-holo-fullres610-moonshot-wait-v6"),
    )
    ap.add_argument("--chromium-checkpoint", type=str, default="40000")
    ap.add_argument(
        "--screenspot-run",
        type=Path,
        default=Path("runs/unjev-md-9b-holo-fullres610-moonshot-wait-v5"),
    )
    ap.add_argument("--screenspot-checkpoint", type=str, default="35000")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-chromium", action="store_true")
    ap.add_argument("--skip-screenspot", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"out_dir": str(args.out_dir)}
    if not args.skip_chromium:
        summary["chromium"] = capture_live_chromium_episodes(
            run_dir=args.chromium_run,
            checkpoint=args.chromium_checkpoint,
            data_root=args.data_root,
            out_dir=args.out_dir / "chromium",
            device=device,
            n_particles=16,
            seed=args.seed,
        )
    elif (args.out_dir / "chromium" / "manifest.json").is_file():
        summary["chromium"] = json.loads((args.out_dir / "chromium" / "manifest.json").read_text(encoding="utf-8"))
    if not args.skip_screenspot:
        summary["screenspot_k16"] = capture_screenspot_k16_showcases(
            run_dir=args.screenspot_run,
            checkpoint=args.screenspot_checkpoint,
            data_root=args.data_root,
            out_dir=args.out_dir / "screenspot_k16",
            device=device,
            n_particles=16,
            batch_size=32,
            seed=args.seed,
        )
    elif (args.out_dir / "screenspot_k16" / "manifest.json").is_file():
        summary["screenspot_k16"] = json.loads((args.out_dir / "screenspot_k16" / "manifest.json").read_text(encoding="utf-8"))
    (args.out_dir / "captures_index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== ALL CAPTURES COMPLETE -> {args.out_dir / 'captures_index.json'} ===")


if __name__ == "__main__":
    main()
