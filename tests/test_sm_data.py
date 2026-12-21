"""Unit & integration tests for unjev/sm Playwright browser env, D_action=142 codec, builder, and eval."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from torch.utils.data import DataLoader

from unjev.sm_data import (
    SmBrowserEpisodeDataset,
    SmBuildConfig,
    SmStepDataset,
    build_sm_dataset,
    verify_sm_dataset_integrity,
)
from unjev.sm_env import (
    PlaywrightBrowserEnv,
    SM_ACTION_DIM,
    SM_BROWSER_FAMILIES,
    SM_HEIGHT,
    SM_WIDTH,
    SmAction,
    SmValidAction,
    decode_sm_action_vector,
    encode_sm_action_vector,
    generate_browser_episode,
    letterbox_image,
    pil_to_sm_hypergan_tensor,
    render_sm_action_overlay,
    sample_sm_action_from_valid,
)
from unjev.sm_eval import (
    evaluate_sm_closed_loop,
    evaluate_sm_offline_predictions,
)
from unjev.vlm.visual101m import compute_instruction_span, decode_instruction_span


def test_sm_letterbox_and_action_codec_roundtrip() -> None:
    # 16:9 widescreen 1920x1080 -> 640x384 letterboxing exact coordinate check
    im = Image.new("RGB", (1920, 1080), (20, 30, 40))
    lb, tf = letterbox_image(im, target_w=SM_WIDTH, target_h=SM_HEIGHT)
    assert lb.size == (SM_WIDTH, SM_HEIGHT)
    # 1920*scale=640 -> scale=1/3, resized_h=360, pad_y=12
    assert tf.resized_w == 640 and tf.resized_h == 360 and abs(tf.pad_y - 12.0) < 1e-3
    cx, cy = tf.map_point_px(960, 540)
    assert abs(cx - 0.5) < 1e-4 and abs(cy - 0.5) < 1e-4
    top_x, top_y = tf.map_point_px(0, 0)
    assert abs(top_x - 0.0) < 1e-4 and abs(top_y - 12.0 / 384.0) < 1e-4

    # D_action = 142 exact roundtrip & gating invariants for all 5 primitives
    instr = "Type 'kestrel@io' into Email and click Submit."
    s0, s1 = compute_instruction_span(instr, "kestrel@io")
    assert s0 > 0 and s1 >= s0
    assert decode_instruction_span(instr, s0, s1) == "kestrel@io"

    actions = [
        SmAction(type="click", x=0.312, y=0.744),
        SmAction(type="type", text="kestrel@io", span_start=s0, span_end=s1),
        SmAction(type="scroll", scroll_dy=0.65),
        SmAction(type="key", key="enter"),
        SmAction(type="done"),
    ]
    for act in actions:
        vec = encode_sm_action_vector(act)
        assert vec.shape == (SM_ACTION_DIM,)
        assert np.isclose(vec[0:5].sum(), 1.0)
        if act.type != "click":
            assert np.allclose(vec[5:7], 0.0)
        if act.type != "scroll":
            assert vec[7] == 0.0
        if act.type != "key":
            assert vec[8] == 1.0 and np.isclose(vec[8:14].sum(), 1.0)
        if act.type != "type":
            assert vec[14] == 1.0 and vec[78] == 1.0
        dec = decode_sm_action_vector(vec, instruction=instr, span_decoder=decode_instruction_span)
        assert dec.type == act.type
        if act.type == "click":
            assert abs(dec.x - act.x) < 1e-5 and abs(dec.y - act.y) < 1e-5
        elif act.type == "type":
            assert dec.span_start == s0 and dec.span_end == s1 and dec.text == "kestrel@io"
        elif act.type == "scroll":
            assert abs(dec.scroll_dy - act.scroll_dy) < 1e-5
        elif act.type == "key":
            assert dec.key == "enter"


def test_playwright_all_six_families_and_overlays() -> None:
    with PlaywrightBrowserEnv() as env:
        for idx, fam in enumerate(SM_BROWSER_FAMILIES):
            ep = generate_browser_episode(f"pw_{idx}", "browser_holdout", "ood_both" if idx % 2 else "in_dist", seed=500 + idx, task_family=fam)
            img, _ = env.reset(ep)
            assert img.size == (SM_WIDTH, SM_HEIGHT)
            rng = random.Random(10 + idx)
            for _ in range(ep.optimal_steps + 4):
                valids = env.get_valid_actions(ep, span_computer=compute_instruction_span)
                assert valids
                act = sample_sm_action_from_valid(rng, rng.choice(valids))
                if act.type == "type":
                    assert act.span_start > 0 and decode_instruction_span(ep.instruction, act.span_start, act.span_end) == act.text
                ov = render_sm_action_overlay(img, ep.instruction, act, valid_actions=valids, extra_particles=[act], output_size=(320, 192))
                assert ov.size == (320, 192)
                arr = pil_to_sm_hypergan_tensor(ov)
                assert arr.shape == (3, 192, 320) and arr.min() >= -1.001 and arr.max() <= 1.001
                img, _, info = env.step(act)
                if info["terminated"]:
                    assert info["goal_satisfied"], f"Oracle failed on {fam}"
                    break


def test_sm_smoke_build_integrity_loader_and_eval(tmp_path: Path) -> None:
    out_root = tmp_path / "sm_smoke"
    cfg = SmBuildConfig(
        raw_dir=tmp_path / "unused_raw",
        out_root=out_root,
        browser_train_episodes=12,
        browser_val_episodes=6,
        browser_holdout_in_dist=4,
        browser_holdout_ood_visual=4,
        browser_holdout_ood_both=4,
        browser_workers=2,
        include_hf=False,
        generate_previews=True,
    )
    manifest = build_sm_dataset(cfg)
    assert manifest["splits"]["train"]["steps"] > 0
    assert manifest["splits"]["browser_holdout"]["steps"] > 0

    audit = verify_sm_dataset_integrity(out_root, check_all_images=True)
    assert audit["cross_split_image_leakage"] == 0
    assert audit["images_checked"] == audit["unique_images"]

    # PyTorch Step Dataset & DataLoader
    ds_tr = SmStepDataset(out_root, split="train", load_images=True)
    assert "step_file_sha256" in ds_tr.resume_identity()
    batch = next(iter(DataLoader(ds_tr, batch_size=4, shuffle=True)))
    assert batch["image"].shape == (4, 3, SM_HEIGHT, SM_WIDTH)
    assert batch["action_vec"].shape == (4, SM_ACTION_DIM)
    assert "global_row_id" in batch
    ds_va = SmStepDataset(out_root, split="val", load_images=False)
    assert int(ds_va[0]["global_row_id"]) == 1_000_000 + int(ds_va[0]["row_id"])

    # Offline oracle evaluation on browser_holdout
    ds_bh = SmStepDataset(out_root, split="browser_holdout", include_alt_modes=False, load_images=False)
    rng = random.Random(7)
    preds, parts = [], []
    for rec in ds_bh.rows:
        vs = [SmValidAction.from_dict(v) for v in rec["valid_actions"]]
        p = [sample_sm_action_from_valid(rng, vs[k % len(vs)]) for k in range(8)]
        preds.append(p[0])
        parts.append(p)
    off = evaluate_sm_offline_predictions(ds_bh, preds, particles_list=parts)
    assert off["overall"]["exact_step_match"] == 1.0
    assert off["overall"]["precision_at_k"] == 1.0
    assert off["overall"]["discrete_mode_coverage"] == 1.0

    # Live closed-loop rollout with dummy background-click policy verifies missed_bbox + filmstrips
    eps = SmBrowserEpisodeDataset(out_root, split="browser_holdout").episodes[:3]
    film_dir = tmp_path / "films"
    cl = evaluate_sm_closed_loop(
        eps,
        policy=lambda img, instr, n_particles=1: [SmAction(type="click", x=0.001, y=0.001)],
        n_particles=1,
        save_filmstrips_dir=film_dir,
        max_filmstrips=2,
        span_computer=compute_instruction_span,
    )
    assert cl["overall"]["episodes"] == 3
    assert cl["overall"]["strict_completion_rate"] == 0.0
    assert len(cl["filmstrips"]) >= 1

    # Tampering with an on-disk PNG must fail byte-hash verification
    first_img = out_root / ds_bh.rows[0]["image_path"]
    orig_bytes = first_img.read_bytes()
    Image.new("RGB", (SM_WIDTH, SM_HEIGHT), (255, 0, 255)).save(first_img, format="PNG")
    with pytest.raises(AssertionError, match="On-disk PNG hash mismatch"):
        verify_sm_dataset_integrity(out_root, check_all_images=True)
    first_img.write_bytes(orig_bytes)

    # Tampering must fail SHA-256 integrity
    sp = out_root / "steps" / "val.jsonl"
    sp.write_text(sp.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        verify_sm_dataset_integrity(out_root)
