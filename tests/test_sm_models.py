"""Comprehensive tests for unjev/sm ParticleGAN models, codec, HyperGAN bridge, and E2E smoke train."""

from __future__ import annotations

import copy
import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path


def _resolve_hypergan_cmd() -> list[str]:
    """Locate the `hypergan` CLI portably across virtualenvs and user installs."""
    for cand in (
        shutil.which("hypergan"),
        str(Path(sys.executable).parent / "hypergan"),
        str(Path.home() / ".local" / "bin" / "hypergan"),
    ):
        if cand and Path(cand).is_file():
            return [cand]
    return [sys.executable, "-m", "hypergan"]

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from particlegan import init as pgan_init
from hypergan.particlegan_runtime import DualSafeSoftmaxMode

from unjev.sm_bridge import (
    SmActionOverlayPreview,
    SmGtOverlayPreview,
    SmHyperGANData,
    SmParticleCloudPreview,
    SmValEvaluator,
    clear_sm_metadata_stores,
    encode_sm_row_id,
)
from unjev.sm_bridge.evaluation import score_sm_action
from unjev.sm_models import (
    SM_ACTION_DIM,
    SM_SPAN_LEN,
    SmAction,
    UnjevSmCritic,
    UnjevSmGenerator,
    UnjevSmQKVCritic,
    UnjevSmQKVGenerator,
    compose_sm_action_tensor,
    decode_sm_action_vector,
    encode_sm_action_vector,
)
from unjev.vlm.qkv_encoder import clear_qkv_cache_stores
from unjev.vlm.visual101m import (
    SM_CACHE_FILE_PREFIX,
    clear_sm_cache_stores,
    compute_instruction_span,
    decode_instruction_span,
)


def _make_synthetic_sm_dataset(
    root: Path,
    *,
    n_train: int = 24,
    n_val: int = 16,
) -> None:
    """Create a self-contained synthetic 640x384 unjev/sm dataset + dedup safetensors cache."""
    img_dir = root / "images"
    steps_dir = root / "steps"
    cache_dir = root / "cache"
    img_dir.mkdir(parents=True, exist_ok=True)
    steps_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Create 4 distinct 640x384 RGB images
    img_rel_paths: list[str] = []
    colors = [(30, 50, 90), (45, 75, 55), (80, 45, 55), (35, 35, 45)]
    for i, col in enumerate(colors):
        rel = f"images/frame_{i}.png"
        arr = np.full((384, 640, 3), col, dtype=np.uint8)
        arr[80:160, 120:260] = (200, 210, 230)
        Image.fromarray(arr, mode="RGB").save(root / rel)
        img_rel_paths.append(rel)

    type_instr = "Focus the email field and type 'alice@example.com' then click Submit"
    t_s0, t_s1 = compute_instruction_span(type_instr, "alice@example.com")
    assert t_s0 >= 1 and t_s1 >= t_s0

    rng = np.random.default_rng(123)

    def _build_split(split: str, count: int) -> None:
        rows: list[dict] = []
        for idx in range(count):
            kind = idx % 5
            img_rel = img_rel_paths[idx % len(img_rel_paths)]
            # Pair rows 0 & 1 in train as a multi-mode state with 2 valid click targets
            if split == "train" and idx in (0, 1):
                ep_id, st_idx = "ep_multi", 0
                is_alt = idx == 1
                cx = 0.25 if idx == 0 else 0.75
                cy = 0.45
                act = SmAction(type="click", x=cx, y=cy)
                valids = [
                    {"type": "click", "mode_id": "m0", "bbox": [0.18, 0.38, 0.32, 0.52]},
                    {"type": "click", "mode_id": "m1", "bbox": [0.68, 0.38, 0.82, 0.52]},
                ]
                instr = "Click either Accept or Confirm button"
                src = "browser_env"
            elif kind == 0:
                ep_id, st_idx, is_alt = f"{split}_ep_{idx}", 0, False
                cx, cy = 0.30, 0.32
                act = SmAction(type="click", x=cx, y=cy)
                # Alternate between bbox click and point-only click (zero bbox like GUIAct/OmniAct)
                if idx % 2 == 0:
                    valids = [{"type": "click", "mode_id": "c0", "bbox": [0.20, 0.22, 0.40, 0.42]}]
                else:
                    valids = [{"type": "click", "mode_id": "c0", "bbox": [0.0, 0.0, 0.0, 0.0], "point": [cx, cy]}]
                instr = "Click the Submit button"
                src = "guiact"
            elif kind == 1:
                ep_id, st_idx, is_alt = f"{split}_ep_{idx}", 0, False
                act = SmAction(type="type", span_start=t_s0, span_end=t_s1, text="alice@example.com")
                valids = [
                    {
                        "type": "type",
                        "mode_id": "t0",
                        "bbox": [0.0, 0.0, 0.0, 0.0],
                        "text": "alice@example.com",
                        "span_start": t_s0,
                        "span_end": t_s1,
                    }
                ]
                instr = type_instr
                src = "browser_env"
            elif kind == 2:
                ep_id, st_idx, is_alt = f"{split}_ep_{idx}", 0, False
                dy = 0.7 if (idx // 5) % 2 == 0 else -0.7
                act = SmAction(type="scroll", scroll_dy=dy)
                valids = [{"type": "scroll", "mode_id": "s0", "bbox": [0.0, 0.0, 0.0, 0.0], "scroll_dir": 1 if dy > 0 else -1}]
                instr = "Scroll down to see Pricing" if dy > 0 else "Scroll up to header"
                src = "guiact"
            elif kind == 3:
                ep_id, st_idx, is_alt = f"{split}_ep_{idx}", 0, False
                key_name = ("enter", "tab", "escape", "backspace", "back")[(idx // 5) % 5]
                act = SmAction(type="key", key=key_name)
                valids = [{"type": "key", "mode_id": "k0", "bbox": [0.0, 0.0, 0.0, 0.0], "key": key_name}]
                instr = f"Press {key_name.upper()} key"
                src = "omniact"
            else:
                ep_id, st_idx, is_alt = f"{split}_ep_{idx}", 0, False
                act = SmAction(type="done")
                valids = [{"type": "done", "mode_id": "d0", "bbox": [0.0, 0.0, 0.0, 0.0]}]
                instr = "Task complete, finish now"
                src = "browser_env"

            rows.append(
                {
                    "row_id": idx,
                    "episode_id": ep_id,
                    "step_idx": st_idx,
                    "is_alt_mode": is_alt,
                    "source": src,
                    "image_path": img_rel,
                    "instruction": instr,
                    "action": act.to_dict(),
                    "valid_actions": valids,
                }
            )

        step_path = steps_dir / f"{split}.jsonl"
        with step_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        # Write deduplicated safetensors cache matching JevVisual101MLookup contract
        n_uniq_img = len(img_rel_paths)
        uniq_instrs = sorted({r["instruction"] for r in rows})
        instr_to_idx = {s: i for i, s in enumerate(uniq_instrs)}
        img_to_idx = {p: i for i, p in enumerate(img_rel_paths)}

        h_vis = torch.from_numpy(rng.standard_normal((n_uniq_img, 240, 1024)).astype(np.float16))
        h_txt = torch.from_numpy(rng.standard_normal((len(uniq_instrs), 64, 1024)).astype(np.float16))
        txt_mask = torch.zeros((len(uniq_instrs), 64), dtype=torch.bool)
        for i, s in enumerate(uniq_instrs):
            n_tok = min(63, max(4, len(s.split()) * 2))
            txt_mask[i, : n_tok + 1] = True
            h_txt[i, n_tok + 1 :] = 0.0

        row_to_img = torch.tensor([img_to_idx[r["image_path"]] for r in rows], dtype=torch.int32)
        row_to_txt = torch.tensor([instr_to_idx[r["instruction"]] for r in rows], dtype=torch.int32)

        save_file(
            {
                "h_vis_grid": h_vis,
                "row_to_img": row_to_img,
                "h_txt": h_txt,
                "txt_mask": txt_mask,
                "row_to_txt": row_to_txt,
            },
            str(cache_dir / f"{SM_CACHE_FILE_PREFIX}_{split}.safetensors"),
        )

    _build_split("train", n_train)
    _build_split("val", n_val)


def test_sm_action_codec_roundtrip_and_unused_head_gating() -> None:
    instr = "Click Search and type 'quantum-flux-99@test.io' into the box"
    s0, s1 = compute_instruction_span(instr, "quantum-flux-99@test.io")
    assert s0 >= 1 and s1 >= s0

    samples = [
        SmAction(type="click", x=0.215, y=0.784),
        SmAction(type="type", span_start=s0, span_end=s1, text="quantum-flux-99@test.io"),
        SmAction(type="scroll", scroll_dy=-0.65),
        SmAction(type="key", key="escape"),
        SmAction(type="done"),
    ]

    for orig in samples:
        vec = encode_sm_action_vector(orig)
        assert vec.shape == (SM_ACTION_DIM,)
        # Unused-head exact gating invariants
        if orig.type != "click":
            assert np.allclose(vec[5:7], 0.0)
        if orig.type != "scroll":
            assert vec[7] == 0.0
        if orig.type != "key":
            assert vec[8] == 1.0 and np.allclose(vec[9:14], 0.0)
        if orig.type != "type":
            assert vec[14] == 1.0 and vec[78] == 1.0

        dec = decode_sm_action_vector(vec, instruction=instr)
        assert dec.type == orig.type
        if orig.type == "click":
            assert abs(dec.x - orig.x) < 1e-5 and abs(dec.y - orig.y) < 1e-5
        elif orig.type == "type":
            assert (dec.span_start, dec.span_end) == (s0, s1)
            assert dec.text == decode_instruction_span(instr, s0, s1)
            assert dec.text == "quantum-flux-99@test.io"
        elif orig.type == "scroll":
            assert abs(dec.scroll_dy - orig.scroll_dy) < 1e-5
        elif orig.type == "key":
            assert dec.key == orig.key

    # Verify upper-triangle coherent span decoding (never outputs s > e even with inverted raw peaks)
    bad_vec = np.zeros(SM_ACTION_DIM, dtype=np.float32)
    bad_vec[1] = 1.0  # type
    bad_vec[8] = 1.0
    bad_vec[14 + 7] = 0.9  # peak start at 7
    bad_vec[14 + 3] = 0.2
    bad_vec[78 + 4] = 0.9  # peak end at 4 (< 7!)
    bad_vec[78 + 8] = 0.1
    mask = np.zeros(SM_SPAN_LEN, dtype=bool)
    mask[:10] = True
    dec_coh = decode_sm_action_vector(bad_vec, txt_mask=mask)
    assert dec_coh.type == "type"
    assert 1 <= dec_coh.span_start <= dec_coh.span_end <= 9


def test_sm_generator_and_critic_init_shapes_and_gradients() -> None:
    torch.manual_seed(0)
    gen = UnjevSmGenerator(z_dim=32, vlm_dim=64, d_model=64, num_heads=4)
    crit = UnjevSmCritic(vlm_dim=64, d_cond=48, d_trunk=96, num_heads=4)
    pgan_init.deterministic_orthogonal_(gen, seed=1, strict=True)
    pgan_init.deterministic_orthogonal_(crit, seed=2, strict=True)

    bsz, k = 3, 16
    h_vis = torch.randn(bsz, 240, 64)
    h_txt = torch.randn(bsz, 64, 64)
    txt_mask = torch.zeros(bsz, 64, dtype=torch.bool)
    txt_mask[:, :12] = True

    z = torch.randn(bsz, 32)
    out = gen(z, h_vis, h_txt, txt_mask)
    assert out.shape == (bsz, SM_ACTION_DIM)
    assert torch.isfinite(out).all()

    z_bk = torch.randn(bsz, k, 32)
    out_bk = gen(z_bk, h_vis, h_txt, txt_mask)
    assert out_bk.shape == (bsz, k, SM_ACTION_DIM)
    # Step-0 particle diversity check on unscaled click xy
    xy_unscaled = out_bk[..., 5:7] / out_bk[..., 0:1].clamp_min(1e-3)
    assert float(xy_unscaled.std(dim=1).mean().item()) > 0.01

    # Critic gradients flow to all 5 sub-heads
    cand = out.detach().clone().requires_grad_(True)
    logits = crit(cand, h_vis, h_txt, txt_mask)
    assert logits.shape == (bsz, 1)
    logits.sum().backward()
    grad = cand.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert float(grad[:, 0:5].abs().mean()) > 0.0
    assert float(grad[:, 5:7].abs().mean()) > 0.0
    assert float(grad[:, 7:8].abs().mean()) > 0.0
    assert float(grad[:, 8:14].abs().mean()) > 0.0
    assert float(grad[:, 14:78].abs().mean()) > 0.0
    assert float(grad[:, 78:142].abs().mean()) > 0.0

    # Regression (#89): exact invariance to arbitrary garbage in padded h_txt[~txt_mask]
    gen.eval()
    crit.eval()
    h_txt_dirty = h_txt.clone()
    h_txt_dirty[~txt_mask] = 100.0 * torch.randn_like(h_txt_dirty[~txt_mask])
    with torch.no_grad():
        g_clean = gen(z, h_vis, h_txt, txt_mask)
        g_dirty = gen(z, h_vis, h_txt_dirty, txt_mask)
        assert float((g_clean - g_dirty).abs().max().item()) < 1e-5

        d_clean = crit(g_clean, h_vis, h_txt, txt_mask)
        d_dirty = crit(g_clean, h_vis, h_txt_dirty, txt_mask)
        assert float((d_clean - d_dirty).abs().max().item()) < 1e-5


def test_sm_critic_fwad_exact_jvp_parity() -> None:
    torch.manual_seed(7)
    crit = UnjevSmCritic(vlm_dim=32, d_cond=32, d_trunk=64, num_heads=4).double().eval()
    pgan_init.deterministic_orthogonal_(crit, seed=11, strict=True)
    crit = crit.double()

    bsz = 2
    cand = compose_sm_action_tensor(
        torch.randn(bsz, 5, dtype=torch.float64),
        torch.tanh(torch.randn(bsz, 2, dtype=torch.float64)),
        torch.randn(bsz, 1, dtype=torch.float64),
        torch.randn(bsz, 6, dtype=torch.float64),
        torch.randn(bsz, 64, dtype=torch.float64),
        torch.randn(bsz, 64, dtype=torch.float64),
    )
    v = torch.randn_like(cand)
    h_vis = torch.randn(bsz, 240, 32, dtype=torch.float64)
    h_txt = torch.randn(bsz, 64, 32, dtype=torch.float64)
    txt_mask = torch.zeros(bsz, 64, dtype=torch.bool)
    txt_mask[:, :14] = True

    with DualSafeSoftmaxMode(), torch.autograd.forward_ad.dual_level():
        dual_c = torch.autograd.forward_ad.make_dual(cand, v)
        dual_out = crit(dual_c, h_vis, h_txt, txt_mask)
        jvp_fwad = torch.autograd.forward_ad.unpack_dual(dual_out).tangent

    eps = 1e-6
    with torch.no_grad():
        y_plus = crit(cand + eps * v, h_vis, h_txt, txt_mask)
        y_minus = crit(cand - eps * v, h_vis, h_txt, txt_mask)
        jvp_fd = (y_plus - y_minus) / (2.0 * eps)

    max_err = float((jvp_fwad - jvp_fd).abs().max().item())
    assert max_err < 1e-7, f"fwAD vs finite-diff JVP mismatch: {max_err}"


def test_sm_v2_direct_type_subpatch_click_and_h_ans_fwad() -> None:
    """Verify v2 Critic (direct_type + subpatch Gaussian click + optional h_ans) & Generator."""
    torch.manual_seed(13)
    for use_h_ans in (False, True):
        gen = UnjevSmGenerator(
            z_dim=16,
            vlm_dim=32,
            d_model=48,
            num_heads=4,
            num_vis_queries=4,
            ptr_scale=5.0,
            refine_max=0.18,
            use_h_ans=use_h_ans,
        )
        crit = UnjevSmCritic(
            vlm_dim=32,
            d_cond=32,
            d_trunk=64,
            num_heads=4,
            num_vis_queries=4,
            use_direct_type=True,
            use_subpatch_click=True,
            use_h_ans=use_h_ans,
            click_direct_scale=2.0,
            span_direct_scale=0.5,
        )
        pgan_init.deterministic_orthogonal_(gen, seed=21, strict=True)
        pgan_init.deterministic_orthogonal_(crit, seed=22, strict=True)

        bsz = 2
        h_vis = torch.randn(bsz, 240, 32)
        h_txt = torch.randn(bsz, 64, 32)
        h_ans = torch.randn(bsz, 32) if use_h_ans else None
        txt_mask = torch.zeros(bsz, 64, dtype=torch.bool)
        txt_mask[:, :12] = True
        z = torch.randn(bsz, 16)

        out = gen(z, h_vis, h_txt, txt_mask, h_ans=h_ans)
        assert out.shape == (bsz, SM_ACTION_DIM) and torch.isfinite(out).all()

        # Padding invariance check on v2 G & D
        gen.eval()
        crit.eval()
        h_txt_dirty = h_txt.clone()
        h_txt_dirty[~txt_mask] = 50.0
        with torch.no_grad():
            assert float((gen(z, h_vis, h_txt, txt_mask, h_ans=h_ans) - gen(z, h_vis, h_txt_dirty, txt_mask, h_ans=h_ans)).abs().max()) < 1e-5
            assert float((crit(out, h_vis, h_txt, txt_mask, h_ans=h_ans) - crit(out, h_vis, h_txt_dirty, txt_mask, h_ans=h_ans)).abs().max()) < 1e-5

        # Float64 fwAD exact JVP parity check
        crit64 = crit.double().eval()
        cand64 = out.detach().double()
        v64 = torch.randn_like(cand64)
        hv64 = h_vis.double()
        ht64 = h_txt.double()
        ha64 = h_ans.double() if h_ans is not None else None
        with DualSafeSoftmaxMode(), torch.autograd.forward_ad.dual_level():
            dual_c = torch.autograd.forward_ad.make_dual(cand64, v64)
            dual_out = crit64(dual_c, hv64, ht64, txt_mask, h_ans=ha64)
            jvp_fwad = torch.autograd.forward_ad.unpack_dual(dual_out).tangent
        eps = 1e-6
        with torch.no_grad():
            jvp_fd = (
                crit64(cand64 + eps * v64, hv64, ht64, txt_mask, h_ans=ha64)
                - crit64(cand64 - eps * v64, hv64, ht64, txt_mask, h_ans=ha64)
            ) / (2.0 * eps)
        max_err = float((jvp_fwad - jvp_fd).abs().max().item())
        assert max_err < 1e-7, f"v2 fwAD mismatch (use_h_ans={use_h_ans}): {max_err}"


def test_sm_data_hard_negatives_previews_and_evaluator(tmp_path: Path) -> None:
    clear_sm_metadata_stores()
    clear_sm_cache_stores()
    _make_synthetic_sm_dataset(tmp_path, n_train=24, n_val=16)

    data = SmHyperGANData(
        root=tmp_path,
        split="train",
        sampling="random",
        preview_width=320,
        preview_height=192,
        include_real_image=True,
        include_wrong_action=True,
        include_alt_modes=True,
        render_real_limit=8,
        hard_negatives=True,
        balanced_sampling=True,
        group_multimode_states=True,
    )
    gen = torch.Generator(device="cpu").manual_seed(99)
    batch = data(16, generator=gen)
    assert set(batch.keys()) == {"real", "action", "wrong_action", "row_id"}
    assert batch["real"].shape == (16, 3, 192, 320)
    assert batch["action"].shape == (16, SM_ACTION_DIM)
    assert batch["wrong_action"].shape == (16, SM_ACTION_DIM)
    assert batch["row_id"].shape == (16,)

    # Zero exact collisions between positive action and hard negative wrong_action
    diff = (batch["action"] - batch["wrong_action"]).abs().max(dim=-1).values
    assert float(diff.min().item()) > 1e-3

    # State dict + resume identity roundtrip
    ident = data.resume_identity()
    assert ident["dataset"] == "SmHyperGANData"
    sd = data.state_dict()
    data.load_state_dict(sd)

    # Preview modules: <16 KB deepcopy/pickle, grad-enabled fast-path returns zeros, no_grad renders RGB
    p_gt = SmGtOverlayPreview(root=tmp_path, preview_width=320, preview_height=192).eval()
    p_pred = SmActionOverlayPreview(root=tmp_path, preview_width=320, preview_height=192).eval()
    p_cloud = SmParticleCloudPreview(root=tmp_path, preview_width=320, preview_height=192).eval()
    assert len(pickle.dumps(copy.deepcopy(p_gt))) < 16_384
    assert len(pickle.dumps(copy.deepcopy(p_pred))) < 16_384
    assert len(pickle.dumps(copy.deepcopy(p_cloud))) < 16_384

    # Grad-enabled fast-path (simulates HyperGAN _capture during training)
    with torch.enable_grad():
        z_gt = p_gt(batch["row_id"][:2])
        assert z_gt.shape == (2, 3, 192, 320) and float(z_gt.abs().max()) == 0.0
        z_fast = p_pred(batch["action"][:2], batch["row_id"][:2])
        assert z_fast.shape == (2, 3, 192, 320) and float(z_fast.abs().max()) == 0.0

    # No-grad preview render (simulates HyperGAN sampling / Observatory preview_worker)
    with torch.no_grad():
        rgb_gt = p_gt(batch["row_id"][:2])
        rgb_pred = p_pred(batch["action"][:2], batch["row_id"][:2])
        cloud = batch["action"][:2].unsqueeze(1).repeat(1, 4, 1)
        rgb_cloud = p_cloud(batch["action"][:2], cloud, batch["row_id"][:2])
        assert rgb_gt.shape == (2, 3, 192, 320) and torch.equal(rgb_gt, batch["real"][:2])
        assert rgb_pred.shape == (2, 3, 192, 320) and float(rgb_pred.std()) > 0.05
        assert rgb_cloud.shape == (2, 3, 192, 320) and float(rgb_cloud.std()) > 0.05

    # Zero-PIL training fast-path (`render_real_limit=0`): emits lightweight placeholder without touching PIL
    fast_data = SmHyperGANData(
        root=tmp_path,
        split="train",
        sampling="random",
        preview_width=320,
        preview_height=192,
        include_real_image=True,
        include_wrong_action=True,
        include_alt_modes=True,
        render_real_limit=0,
        hard_negatives=True,
        balanced_sampling=True,
        group_multimode_states=True,
    )
    from unjev.sm_bridge.data import get_sm_metadata_store as _get_store

    st_fast = _get_store(tmp_path)
    orig_gt_u8 = st_fast.get_gt_overlay_u8
    try:
        def _fail_pil(*_a, **_kw):
            raise AssertionError("render_real_limit=0 must never render PIL overlays during training batches")

        st_fast.get_gt_overlay_u8 = _fail_pil  # type: ignore[method-assign]
        fb = fast_data(16, generator=torch.Generator(device="cpu").manual_seed(99))
    finally:
        st_fast.get_gt_overlay_u8 = orig_gt_u8  # type: ignore[method-assign]
    assert fb["real"].shape == (16, 1, 144, 144) and fb["real"].dtype == torch.float16
    assert torch.equal(fb["row_id"], batch["row_id"])
    assert torch.equal(fb["action"], batch["action"])
    assert torch.equal(fb["wrong_action"], batch["wrong_action"])

    # Random sampling with include_real_image=False emits floating-point tensor for HyperGAN ReferenceTrainer.batch()
    noimg_train = SmHyperGANData(
        root=tmp_path, split="train", sampling="random", include_real_image=False, include_wrong_action=False
    )
    nb = noimg_train(8, generator=torch.Generator(device="cpu").manual_seed(3))
    assert nb["real"].shape == (8, 1) and nb["real"].is_floating_point()

    # Val sequential data + SmValEvaluator oracle score == 1.0
    val_data = SmHyperGANData(
        root=tmp_path,
        split="val",
        sampling="sequential",
        include_real_image=False,
        include_wrong_action=False,
        include_alt_modes=False,
    )
    vb = val_data(16, generator=torch.Generator(device="cpu").manual_seed(1))
    evaluator = SmValEvaluator(root=tmp_path)
    metrics = evaluator.evaluate(
        batches=[{"generated": vb["action"], "reference": vb["row_id"]}],
        context={},
    )
    assert metrics["exact_step_match"] == pytest.approx(1.0)
    assert metrics["action_type_acc"] == pytest.approx(1.0)
    assert metrics["click_in_bbox"] == pytest.approx(1.0)
    assert metrics["span_exact"] == pytest.approx(1.0)
    assert metrics["scroll_dir_acc"] == pytest.approx(1.0)
    assert metrics["key_acc"] == pytest.approx(1.0)

    # Regression (#89): sequential val deterministic_shuffle interleaves concatenated sources
    concat_dir = tmp_path / "concat_sources"
    _make_synthetic_sm_dataset(concat_dir, n_train=16, n_val=30)
    val_jsonl = concat_dir / "steps" / "val.jsonl"
    raw_lines = [json.loads(ln) for ln in val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, r in enumerate(raw_lines):
        r["source"] = "omniact" if i < 10 else ("guiact_web_single" if i < 20 else "playwright_browser")
    val_jsonl.write_text("\n".join(json.dumps(r) for r in raw_lines) + "\n", encoding="utf-8")
    clear_sm_metadata_stores()
    seq_data = SmHyperGANData(
        root=concat_dir,
        split="val",
        sampling="sequential",
        include_real_image=False,
        include_wrong_action=False,
        include_alt_modes=False,
    )
    first_b = seq_data(12, generator=torch.Generator(device="cpu").manual_seed(0))
    from unjev.sm_bridge.data import get_sm_metadata_store

    st_c = get_sm_metadata_store(concat_dir)
    seen_srcs = {st_c.get_record_by_global_id(int(g))["source"] for g in first_b["row_id"].tolist()}
    assert seen_srcs == {"omniact", "guiact_web_single", "playwright_browser"}

    # Heterogeneous multi-mode valid_actions check (click OR key enter)
    het_rec = {
        "action": SmAction(type="click", x=0.5, y=0.5).to_dict(),
        "valid_actions": [
            {"type": "click", "bbox": [0.4, 0.4, 0.6, 0.6]},
            {"type": "key", "bbox": [0.0, 0.0, 0.0, 0.0], "key": "enter"},
        ],
        "source": "browser_env",
    }
    assert score_sm_action(SmAction(type="key", key="enter"), het_rec)["exact_match"] is True
    assert score_sm_action(SmAction(type="key", key="escape"), het_rec)["exact_match"] is False


def test_sm_hypergan_e2e_smoke_train_and_eval_loader(tmp_path: Path) -> None:
    clear_sm_metadata_stores()
    clear_sm_cache_stores()
    data_root = tmp_path / "sm_data"
    run_dir = tmp_path / "sm_run"
    _make_synthetic_sm_dataset(data_root, n_train=24, n_val=16)

    cfg_path = tmp_path / "smoke_sm.toml"
    cfg_path.write_text(
        f"""
format = "hypergan-model/1"
name = "unjev-sm-smoke"
defaults = "particlegan:unified_v20"

[data]
factory = "unjev.sm_bridge:SmHyperGANData"
args = {{ root = "{data_root}", split = "train", sampling = "random", preview_width = 160, preview_height = 96, include_real_image = true, include_wrong_action = true, include_alt_modes = true, render_real_limit = 4, hard_negatives = true, balanced_sampling = true, group_multimode_states = true }}

[prior]
kind = "particles"
z_dim = 16
num_particles = 64
initialization_seed = 2

[networks.jev_features]
role = "auxiliary"
trainable = false
inputs = {{ row_id = "batch.row_id" }}
module = "unjev.vlm.visual101m:JevVisual101MLookup"
args = {{ cache_dir = "{data_root / 'cache'}", split = "auto", resident_on_cuda = false, resident_on_cpu = false, verify_sha256 = false }}

[networks.generator]
role = "generator"
inputs = {{ z = "latent", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask" }}
module = "unjev.sm_models:UnjevSmGenerator"
args = {{ z_dim = 16, vlm_dim = 1024, d_model = 64, num_heads = 4, grid_h = 12, grid_w = 20, max_txt_len = 64 }}

[networks.discriminator]
role = "critic"
inputs = {{ candidate = "candidate", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask" }}
module = "unjev.sm_models:UnjevSmCritic"
args = {{ vlm_dim = 1024, d_cond = 48, d_trunk = 96, num_heads = 4, grid_h = 12, grid_w = 20, max_txt_len = 64 }}

[networks.preview_pred]
role = "auxiliary"
trainable = false
inputs = {{ action = "generator", row_id = "batch.row_id", txt_mask = "jev_features.txt_mask" }}
module = "unjev.sm_bridge:SmActionOverlayPreview"
args = {{ root = "{data_root}", preview_width = 160, preview_height = 96 }}

[networks.cloud_latents]
role = "auxiliary"
trainable = false
inputs = {{ latent = "latent" }}
module = "unjev.hypergan_bridge:ParticleCloudLatents"
args = {{ num_particles = 4, seed = 10001 }}

[networks.gen_cloud]
role = "auxiliary"
reuse = "generator"
inputs = {{ z = "cloud_latents", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask" }}

[networks.preview_cloud]
role = "auxiliary"
trainable = false
inputs = {{ action = "generator", cloud_actions = "gen_cloud", row_id = "batch.row_id", txt_mask = "jev_features.txt_mask" }}
module = "unjev.sm_bridge:SmParticleCloudPreview"
args = {{ root = "{data_root}", preview_width = 160, preview_height = 96 }}

[[losses]]
type = "adversarial"
critic = "discriminator"
weight = 1.0
penalty = 1.0
real = "batch.action"
fake = "generator"

[[losses]]
type = "adversarial"
id = "mismatch"
critic = "discriminator"
critic_weight = 0.5
generator_weight = 0.0
penalty = 0.0
real = "batch.action"
fake = "batch.wrong_action"

[[losses]]
type = "prior"

[train]
steps = 4
batch_size = 8
seed = 0
device = "cpu"
precision = "float32"
initialization = "deterministic_orthogonal"
ema = 0.995
phase_draws = "shared"
data_rng_device = "cpu"

[run]
checkpoint_every = 4
preview_every = 4
progress_every = 2

[checkpoints]
keep_last = 2
keep_best = {{ metric = "sm_val.exact_step_match", mode = "max", count = 1 }}
export_bundle = "on_eval"

[sampling]
count = 4
seed = 10000
output = "preview_pred"
comparison = [
  {{ label = "GT Overlay", binding = "batch.real" }},
  {{ label = "Agent Pred", binding = "preview_pred" }},
  {{ label = "4-Particle Cloud", binding = "preview_cloud" }},
]

[evaluations.sm_val]
factory = "unjev.sm_bridge:SmValEvaluator"
output = "generator"
inputs = {{ generated = "generated", reference = "reference" }}
every = 4
timeout = 120
on_error = "fail"
on_busy = "skip"
device = "cpu"
samples = 16
batch_size = 8
seed = 34002

[evaluations.sm_val.args]
root = "{data_root}"

[evaluations.sm_val.data]
factory = "unjev.sm_bridge:SmHyperGANData"
args = {{ root = "{data_root}", split = "val", sampling = "sequential", preview_width = 160, preview_height = 96, include_real_image = false, include_wrong_action = false, include_alt_modes = false }}
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            *_resolve_hypergan_cmd(),
            "train",
            str(cfg_path),
            "--run-dir",
            str(run_dir),
            "--no-server",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"hypergan train failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # Verify Observatory 3-column comparison preview (non-blank!) & sm_val evaluation receipt exist
    comp_pngs = list((run_dir / "previews").rglob("comparison.png"))
    assert comp_pngs, f"No Observatory comparison.png produced under {run_dir / 'previews'}"
    comp_arr = np.asarray(Image.open(comp_pngs[-1]).convert("RGB"))
    assert float(comp_arr.std()) > 10.0, "Observatory comparison.png appears blank!"

    receipts = list((run_dir / "metrics" / "evaluations").rglob("receipt.json"))
    assert receipts, f"No evaluation receipts produced under {run_dir / 'metrics' / 'evaluations'}"
    parsed = [json.loads(p.read_text(encoding="utf-8")) for p in receipts]
    val_receipts = [r for r in parsed if r.get("metric_id") == "sm_val" and r.get("status") == "complete"]
    assert val_receipts, f"Expected completed sm_val receipt, got: {parsed}"
    vals = val_receipts[-1]["result"]["values"]
    for key in ("exact_step_match", "action_type_acc", "click_in_bbox", "span_exact", "scroll_dir_acc", "key_acc"):
        assert key in vals and 0.0 <= float(vals[key]) <= 1.0

    # Verify scripts/eval_sm_holdout.py loads checkpoint & evaluates cached val split cleanly
    out_eval = tmp_path / "holdout_eval"
    eval_proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "eval_sm_holdout.py"),
            "--run",
            str(run_dir),
            "--checkpoint",
            "latest",
            "--data-root",
            str(data_root),
            "--out",
            str(out_eval),
            "--device",
            "cpu",
            "--splits",
            "val",
            "--n-particles",
            "4",
            "--batch-size",
            "8",
            "--skip-closed-loop",
            "--no-verify-sha256",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_proc.returncode == 0, (
        f"eval_sm_holdout.py failed:\nSTDOUT:\n{eval_proc.stdout}\nSTDERR:\n{eval_proc.stderr}"
    )
    summary = json.loads((out_eval / "summary.json").read_text(encoding="utf-8"))
    assert summary["meta"]["step"] == 4
    assert summary["meta"]["has_critic"] is True
    assert "val" in summary["offline"]
    assert "k4_rerank" in summary["offline"]["val"]
    assert "k4_diversity" in summary["offline"]["val"]


def test_sm_qkv960_models_fwad_and_hypergan_e2e_smoke(tmp_path: Path) -> None:
    """Verify UnjevSmQKVGenerator & UnjevSmQKVCritic (fwAD JVP, pad invariance, HyperGAN E2E + eval)."""
    clear_sm_metadata_stores()
    clear_qkv_cache_stores()

    # 1. Strict orthogonal init + pad invariance + float64 fwAD JVP parity
    torch.manual_seed(17)
    gen = UnjevSmQKVGenerator(z_dim=16, attn_channels=16, vis_dim=32, txt_dim=32, ans_dim=32, d_model=48, d_spatial=32).eval()
    crit = UnjevSmQKVCritic(attn_channels=16, vis_dim=32, txt_dim=32, ans_dim=32, d_cond=32, d_trunk=64).eval()
    pgan_init.deterministic_orthogonal_(gen, seed=31, strict=True)
    pgan_init.deterministic_orthogonal_(crit, seed=32, strict=True)

    bsz = 2
    attn = torch.randn(bsz, 540, 16)
    hvis = torch.randn(bsz, 135, 32)
    htxt = torch.randn(bsz, 64, 32)
    hans = torch.randn(bsz, 32)
    mask = torch.zeros(bsz, 64, dtype=torch.bool)
    mask[:, :12] = True
    z = torch.randn(bsz, 16)

    with torch.no_grad():
        out = gen(z, attn, hvis, htxt, mask, hans)
        assert out.shape == (bsz, SM_ACTION_DIM) and torch.isfinite(out).all()
        htxt_dirty = htxt.clone()
        htxt_dirty[~mask] = 123.0
        assert float((out - gen(z, attn, hvis, htxt_dirty, mask, hans)).abs().max()) < 1e-5
        assert float((crit(out, attn, hvis, htxt, mask, hans) - crit(out, attn, hvis, htxt_dirty, mask, hans)).abs().max()) < 1e-5

    crit64 = crit.double().eval()
    cand64 = out.detach().double()
    v64 = torch.randn_like(cand64)
    with DualSafeSoftmaxMode(), torch.autograd.forward_ad.dual_level():
        dc = torch.autograd.forward_ad.make_dual(cand64, v64)
        dout = crit64(dc, attn.double(), hvis.double(), htxt.double(), mask, hans.double())
        jvp = torch.autograd.forward_ad.unpack_dual(dout).tangent
    eps = 1e-6
    with torch.no_grad():
        fd = (
            crit64(cand64 + eps * v64, attn.double(), hvis.double(), htxt.double(), mask, hans.double())
            - crit64(cand64 - eps * v64, attn.double(), hvis.double(), htxt.double(), mask, hans.double())
        ) / (2.0 * eps)
    assert float((jvp - fd).abs().max().item()) < 1e-7

    # 2. Full HyperGAN CPU E2E smoke train with JevQKVLookup + eval_sm_holdout.py auto-detection
    data_root = tmp_path / "sm_qkv_data"
    run_dir = tmp_path / "sm_qkv_run"
    _make_synthetic_sm_dataset(data_root, n_train=24, n_val=16)

    rng = np.random.default_rng(77)
    cache_dir = data_root / "cache"
    tag = "onejev08b_qkv960"
    for split, count in (("train", 24), ("val", 16)):
        save_file(
            {
                "attn_grid": torch.from_numpy(rng.standard_normal((count, 540, 48)).astype(np.float16)),
                "h_vis_grid": torch.from_numpy(rng.standard_normal((4, 135, 1024)).astype(np.float16)),
                "row_to_img": torch.tensor([i % 4 for i in range(count)], dtype=torch.int32),
                "h_txt": torch.from_numpy(rng.standard_normal((count, 64, 1024)).astype(np.float16)),
                "txt_mask": torch.ones((count, 64), dtype=torch.bool),
                "h_ans": torch.from_numpy(rng.standard_normal((count, 1024)).astype(np.float16)),
            },
            str(cache_dir / f"{tag}_{split}.safetensors"),
        )

    cfg_path = tmp_path / "smoke_qkv960.toml"
    cfg_path.write_text(
        f"""
format = "hypergan-model/1"
name = "unjev-sm-qkv-smoke"
defaults = "particlegan:unified_v20"

[data]
factory = "unjev.sm_bridge:SmHyperGANData"
args = {{ root = "{data_root}", split = "train", sampling = "random", preview_width = 160, preview_height = 96, include_real_image = true, include_wrong_action = true, include_alt_modes = true, render_real_limit = 0, hard_negatives = true, balanced_sampling = true, group_multimode_states = true }}

[prior]
kind = "particles"
z_dim = 16
num_particles = 64
initialization_seed = 2

[networks.jev_features]
role = "auxiliary"
trainable = false
inputs = {{ row_id = "batch.row_id" }}
module = "unjev.vlm.qkv_encoder:JevQKVLookup"
args = {{ cache_dir = "{cache_dir}", tag = "{tag}", split = "auto", resident_on_cuda = false, resident_on_cpu = false, verify_sha256 = false }}

[networks.generator]
role = "generator"
inputs = {{ z = "latent", attn_grid = "jev_features.attn_grid", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask", h_ans = "jev_features.h_ans" }}
module = "unjev.sm_models:UnjevSmQKVGenerator"
args = {{ z_dim = 16, attn_channels = 48, vis_dim = 1024, txt_dim = 1024, ans_dim = 1024, d_model = 48, d_spatial = 32, num_heads = 4 }}

[networks.discriminator]
role = "critic"
inputs = {{ candidate = "candidate", attn_grid = "jev_features.attn_grid", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask", h_ans = "jev_features.h_ans" }}
module = "unjev.sm_models:UnjevSmQKVCritic"
args = {{ attn_channels = 48, vis_dim = 1024, txt_dim = 1024, ans_dim = 1024, d_cond = 32, d_trunk = 64, num_heads = 4 }}

[networks.preview_gt]
role = "auxiliary"
trainable = false
inputs = {{ row_id = "batch.row_id" }}
module = "unjev.sm_bridge:SmGtOverlayPreview"
args = {{ root = "{data_root}", preview_width = 160, preview_height = 96 }}

[networks.preview_pred]
role = "auxiliary"
trainable = false
inputs = {{ action = "generator", row_id = "batch.row_id", txt_mask = "jev_features.txt_mask" }}
module = "unjev.sm_bridge:SmActionOverlayPreview"
args = {{ root = "{data_root}", preview_width = 160, preview_height = 96 }}

[[losses]]
type = "adversarial"
critic = "discriminator"
weight = 1.0
penalty = 1.0
real = "batch.action"
fake = "generator"

[[losses]]
type = "adversarial"
id = "mismatch"
critic = "discriminator"
critic_weight = 0.5
generator_weight = 0.0
penalty = 0.0
real = "batch.action"
fake = "batch.wrong_action"

[[losses]]
type = "prior"

[train]
steps = 4
batch_size = 8
seed = 0
device = "cpu"
precision = "float32"
initialization = "deterministic_orthogonal"
ema = 0.995
phase_draws = "shared"
data_rng_device = "cpu"

[run]
checkpoint_every = 4
preview_every = 4
progress_every = 2

[checkpoints]
keep_last = 2
keep_best = {{ metric = "sm_val.exact_step_match", mode = "max", count = 1 }}
export_bundle = "on_eval"

[sampling]
count = 4
seed = 10000
output = "preview_pred"
comparison = [
  {{ label = "GT Overlay", binding = "preview_gt" }},
  {{ label = "Agent Pred", binding = "preview_pred" }},
]

[evaluations.sm_val]
factory = "unjev.sm_bridge:SmValEvaluator"
output = "generator"
inputs = {{ generated = "generated", reference = "reference" }}
every = 4
timeout = 120
on_error = "fail"
on_busy = "skip"
device = "cpu"
samples = 16
batch_size = 8
seed = 34002

[evaluations.sm_val.args]
root = "{data_root}"

[evaluations.sm_val.data]
factory = "unjev.sm_bridge:SmHyperGANData"
args = {{ root = "{data_root}", split = "val", sampling = "sequential", preview_width = 160, preview_height = 96, include_real_image = false, include_wrong_action = false, include_alt_modes = false }}
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [*_resolve_hypergan_cmd(), "train", str(cfg_path), "--run-dir", str(run_dir), "--no-server"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"QKV hypergan train failed:\n{proc.stdout}\n{proc.stderr}"

    # Verify preview_gt renders non-blank GT Overlay column alongside Agent Pred with render_real_limit=0
    comp_pngs = list((run_dir / "previews").rglob("comparison.png"))
    assert comp_pngs, f"No comparison.png produced under {run_dir / 'previews'}"
    comp_arr = np.asarray(Image.open(comp_pngs[-1]).convert("RGB"))
    gt_col = comp_arr[24:, :160, :]
    pred_col = comp_arr[24:, 160:320, :]
    assert float(gt_col.std()) > 10.0, "preview_gt GT Overlay column appears blank!"
    assert float(pred_col.std()) > 10.0, "preview_pred Agent Pred column appears blank!"

    out_eval = tmp_path / "qkv_holdout_eval"
    eval_proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "eval_sm_holdout.py"),
            "--run",
            str(run_dir),
            "--checkpoint",
            "latest",
            "--data-root",
            str(data_root),
            "--out",
            str(out_eval),
            "--device",
            "cpu",
            "--splits",
            "val",
            "--n-particles",
            "4",
            "--batch-size",
            "8",
            "--skip-closed-loop",
            "--no-verify-sha256",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_proc.returncode == 0, f"QKV eval_sm_holdout failed:\n{eval_proc.stdout}\n{eval_proc.stderr}"
    summary = json.loads((out_eval / "summary.json").read_text(encoding="utf-8"))
    assert summary["meta"]["feature_mode"] == "qkv"
    assert summary["meta"]["cache_tag"] == tag
    assert summary["meta"]["has_critic"] is True
    assert "val" in summary["offline"]

