"""CPU unit tests for parallel-episode streaming, FullRes-610/609 stream context,
UnjevEpisodeMemoryModule, ArenaAgent/eval_sm_holdout/SmValEvaluator episode memory
threading, and the <=5k-step HyperGAN vs ParticleStream bakeoff TOMLs.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

from particlegan import bind_formulation_records, get_recipe
from particlegan.init import deterministic_orthogonal_

from hypergan.particlegan_runtime import invoke_critic_penalty
from unjev.arena.agent import ArenaAgent, _forward_crit, _forward_gen
from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaAction, ArenaObs
from unjev.hndl_models import (
    RollingActionHistoryBuffer,
    UnjevEpisodeMemoryModule,
    UnjevSmHndlNoNormFullRes609Critic,
    UnjevSmHndlNoNormFullRes610Generator,
)
from unjev.hndl_models.stream_memory import (
    detect_memory_component_name,
    load_memory_component_from_bundle,
)
from unjev.sm_bridge.data import SmHyperGANData, clear_sm_metadata_stores, decode_sm_row_id
from unjev.sm_bridge.evaluation import SmValEvaluator
from unjev.sm_models.action_codec import SM_ACTION_DIM_6, SmAction, encode_sm_action_vector, split_sm_action_tensor
from unjev.vlm.qkv_encoder import QKV_SHARDED_LAYOUT, clear_qkv_cache_stores

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_qkv(
    bsz: int = 2,
    *,
    attn_c: int = 16,
    feat_d: int = 64,
    z_dim: int = 32,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn((bsz, z_dim), generator=g, dtype=dtype)
    attn_grid = torch.randn((bsz, 540, attn_c), generator=g, dtype=dtype)
    h_vis_grid = torch.randn((bsz, 135, feat_d), generator=g, dtype=dtype)
    h_txt = torch.randn((bsz, 64, feat_d), generator=g, dtype=dtype)
    h_ans = torch.randn((bsz, feat_d), generator=g, dtype=dtype)
    txt_mask = torch.zeros((bsz, 64), dtype=torch.bool)
    for i in range(bsz):
        txt_mask[i, : (10 if i % 2 == 0 else 6)] = True
    h_txt = h_txt * txt_mask.unsqueeze(-1).to(dtype=dtype)
    return z, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans


def _build_synthetic_episode_dataset(tmp_path: Path, split: str = "train_v4") -> tuple[Path, list[dict[str, Any]]]:
    """Create a synthetic dataset with single-step, multi-step, AND non-contiguous step_idx episodes."""
    root = tmp_path / "md_ep_synth"
    (root / "steps").mkdir(parents=True, exist_ok=True)
    img_p = root / "frame.png"
    Image.new("RGB", (64, 40), (18, 24, 34)).save(img_p)

    # Episode definitions: (episode_id, raw_step_indices, source)
    ep_specs = [
        ("ep_single_0", [0], "guiact_web_single"),
        ("ep_single_1", [0], "os_atlas_linux"),
        ("ep_single_2", [0], "guiact_web_single"),
        ("ep_multi_len2", [0, 1], "pillar2_web"),
        ("ep_multi_len4", [0, 1, 2, 3], "pillar2_web"),
        ("ep_multi_len7", [0, 1, 2, 3, 4, 5, 6], "aguvis_guide"),
        # Subsampled game episode whose raw step_idx starts at 1 and skips ticks (like md_train_v4_dodge_*)
        ("ep_subsampled_a", [1, 2, 10], "pillar3_game"),
        ("ep_subsampled_b", [0, 1, 4, 8], "pillar3_game"),
    ]
    rows: list[dict[str, Any]] = []
    rid = 0
    for ep_name, raw_steps, src in ep_specs:
        prev_list: list[dict[str, Any]] = []
        hb = "short" if len(raw_steps) <= 2 else ("med" if len(raw_steps) <= 6 else "long")
        for st_i, raw_step in enumerate(raw_steps):
            act = (
                SmAction(type="wait")
                if (src == "pillar3_game" and st_i % 2 == 0)
                else SmAction(type="click", x=0.2 + 0.1 * (st_i % 5), y=0.3 + 0.08 * (rid % 5))
            )
            act_d = act.to_dict()
            rows.append(
                {
                    "row_id": rid,
                    "episode_id": ep_name,
                    "step_idx": raw_step,
                    "source": src,
                    "horizon_bucket": hb,
                    "instruction": f"Step {raw_step} of {ep_name}",
                    "image_path": str(img_p),
                    "action": act_d,
                    "valid_actions": (
                        [{"type": "wait"}]
                        if act.type == "wait"
                        else [{"type": "click", "bbox": [act.x - 0.05, act.y - 0.05, act.x + 0.05, act.y + 0.05]}]
                    ),
                    "prev_actions": list(prev_list[:4]),
                }
            )
            prev_list.insert(0, act_d)
            rid += 1

    # Shuffle row storage order in JSONL to ensure episode_stream sorts strictly by step_idx!
    rng = np.random.default_rng(1234)
    shuffled_rows = [rows[int(i)] for i in rng.permutation(len(rows))]
    (root / "steps" / f"{split}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in shuffled_rows) + "\n", encoding="utf-8"
    )
    return root, rows


def test_sm_hypergan_data_episode_stream_b1_b8_monotonic_resets_and_resume(tmp_path: Path) -> None:
    """Verify SmHyperGANData(sampling='episode_stream') for B=1, B=8, sharded multi-GPU, federated reset, and resume."""
    clear_sm_metadata_stores()
    root, rows = _build_synthetic_episode_dataset(tmp_path, split="train_v4")
    by_rid = {int(r["row_id"]): r for r in rows}

    # Guardrails
    with pytest.raises(ValueError, match="sampling must be"):
        SmHyperGANData(root=root, split="train_v4", sampling="invalid_mode")
    with pytest.raises(ValueError, match="min_episode_len"):
        SmHyperGANData(root=root, split="train_v4", sampling="episode_stream", min_episode_len=0)
    with pytest.raises(ValueError, match="multi_step_prob"):
        SmHyperGANData(root=root, split="train_v4", sampling="episode_stream", multi_step_prob=1.5)

    # 1. Strict B=1 single-stream and B=8 parallel-slot monotonicity & exact episode_reset triggers
    for bsz in (1, 8):
        ds = SmHyperGANData(
            root=root,
            split="train_v4",
            sampling="episode_stream",
            num_action_types=6,
            include_real_image=True,
            render_real_limit=0,
            include_wrong_action=False,
            include_alt_modes=False,
            history_len=4,
        )
        gen = torch.Generator(device="cpu").manual_seed(77 + bsz)
        prev_slot_ep: list[str | None] = [None] * bsz
        prev_slot_raw_step: list[int] = [-1] * bsz
        prev_slot_ep_step: list[int] = [-1] * bsz
        prev_slot_ep_id: list[int] = [-1] * bsz
        saw_subsampled_reset = False

        for t in range(30):
            batch = ds(bsz, generator=gen)
            assert set(batch.keys()) >= {
                "real",
                "action",
                "row_id",
                "prev_actions",
                "prev_mask",
                "episode_reset",
                "episode_step",
                "episode_id",
            }
            assert batch["real"].shape == (bsz, 1, 144, 144) and batch["real"].dtype == torch.float16
            assert batch["action"].shape == (bsz, SM_ACTION_DIM_6)
            assert batch["episode_reset"].shape == (bsz,) and batch["episode_reset"].dtype == torch.bool
            assert batch["episode_step"].shape == (bsz,) and batch["episode_step"].dtype == torch.int64
            assert batch["episode_id"].shape == (bsz,) and batch["episode_id"].dtype == torch.int64

            for b in range(bsz):
                _, local_rid = decode_sm_row_id(int(batch["row_id"][b].item()))
                rec = by_rid[local_rid]
                ep_name = str(rec["episode_id"])
                raw_step = int(rec["step_idx"])
                ep_step = int(batch["episode_step"][b].item())
                ep_reset = bool(batch["episode_reset"][b].item())
                ep_inst = int(batch["episode_id"][b].item())

                if ep_name == "ep_subsampled_a" and raw_step == 1:
                    assert ep_reset is True and ep_step == 0
                    saw_subsampled_reset = True

                if t == 0:
                    assert ep_reset is True and ep_step == 0
                else:
                    if ep_reset:
                        assert ep_step == 0
                        assert ep_inst != prev_slot_ep_id[b]
                    else:
                        assert ep_name == prev_slot_ep[b]
                        assert ep_inst == prev_slot_ep_id[b]
                        assert ep_step == prev_slot_ep_step[b] + 1
                        assert raw_step > prev_slot_raw_step[b]

                prev_slot_ep[b] = ep_name
                prev_slot_raw_step[b] = raw_step
                prev_slot_ep_step[b] = ep_step
                prev_slot_ep_id[b] = ep_inst

        assert saw_subsampled_reset, f"Expected subsampled non-zero-start episode reset at B={bsz}"

    # 2. Bit-exact checkpoint/resume parity via state_dict() / load_state_dict()
    ds_a = SmHyperGANData(
        root=root, split="train_v4", sampling="episode_stream", num_action_types=6,
        include_real_image=False, include_wrong_action=False, history_len=4,
    )
    gen_a = torch.Generator(device="cpu").manual_seed(2026)
    for _ in range(9):
        _ = ds_a(8, generator=gen_a)
    saved_state = copy.deepcopy(ds_a.state_dict())
    saved_rng = gen_a.get_state().clone()

    ds_b = SmHyperGANData(
        root=root, split="train_v4", sampling="episode_stream", num_action_types=6,
        include_real_image=False, include_wrong_action=False, history_len=4,
    )
    ds_b.load_state_dict(saved_state)
    gen_b = torch.Generator(device="cpu")
    gen_b.set_state(saved_rng)
    for _ in range(15):
        ba = ds_a(8, generator=gen_a)
        bb = ds_b(8, generator=gen_b)
        for key in ("row_id", "action", "episode_reset", "episode_step", "episode_id", "prev_actions", "prev_mask"):
            assert torch.equal(ba[key], bb[key]), f"Resume mismatch on {key}"

    with pytest.raises(ValueError, match="episode_stream"):
        ds_b.load_state_dict({"cursor": 0})

    # 3. Filtering (`min_episode_len=2`) & mixing (`multi_step_prob`)
    ds_multi = SmHyperGANData(
        root=root, split="train_v4", sampling="episode_stream", num_action_types=6,
        include_real_image=False, include_wrong_action=False, min_episode_len=2,
    )
    assert len(ds_multi._single_episode_ids) == 0 and len(ds_multi._multi_episode_ids) == 5
    gen_m = torch.Generator(device="cpu").manual_seed(9)
    for _ in range(10):
        bm = ds_multi(4, generator=gen_m)
        for gid in bm["row_id"].tolist():
            _, lrid = decode_sm_row_id(gid)
            assert not by_rid[lrid]["episode_id"].startswith("ep_single_")

    ds_single_only = SmHyperGANData(
        root=root, split="train_v4", sampling="episode_stream", num_action_types=6,
        include_real_image=False, include_wrong_action=False, multi_step_prob=0.0,
    )
    gen_s = torch.Generator(device="cpu").manual_seed(11)
    bs_out = ds_single_only(4, generator=gen_s)
    assert bool(bs_out["episode_reset"].all().item())
    for gid in bs_out["row_id"].tolist():
        _, lrid = decode_sm_row_id(gid)
        assert by_rid[lrid]["episode_id"].startswith("ep_single_")

    # 4. Multi-GPU rank sharding (world_size=2) & federated `reset_sampler()` + `stream_seed_offset`
    ds_r0 = SmHyperGANData(
        root=root, split="train_v4", sampling="episode_stream", num_action_types=6,
        include_real_image=False, include_wrong_action=False,
    )
    ds_r1 = SmHyperGANData(
        root=root, split="train_v4", sampling="episode_stream", num_action_types=6,
        include_real_image=False, include_wrong_action=False,
    )
    ds_full = SmHyperGANData(
        root=root, split="train_v4", sampling="episode_stream", num_action_types=6,
        include_real_image=False, include_wrong_action=False,
    )
    g0 = torch.Generator(device="cpu").manual_seed(555)
    g1 = torch.Generator(device="cpu").manual_seed(555)
    gf = torch.Generator(device="cpu").manual_seed(555)
    for _ in range(10):
        b0 = ds_r0(8, generator=g0, rank=0, world_size=2)
        b1 = ds_r1(8, generator=g1, rank=1, world_size=2)
        bf = ds_full(8, generator=gf)
        assert torch.equal(torch.cat((b0["row_id"], b1["row_id"]), dim=0), bf["row_id"])
        assert torch.equal(torch.cat((b0["episode_reset"], b1["episode_reset"]), dim=0), bf["episode_reset"])
        assert torch.equal(torch.cat((b0["episode_id"], b1["episode_id"]), dim=0), bf["episode_id"])

    # Federated reset_sampler() diverges cleanly on new seed
    ds_r0.reset_sampler()
    b_isl0 = ds_r0(4, generator=torch.Generator(device="cpu").manual_seed(100))
    ds_r0.reset_sampler()
    b_isl1 = ds_r0(4, generator=torch.Generator(device="cpu").manual_seed(104829))
    assert not torch.equal(b_isl0["row_id"], b_isl1["row_id"])

    # 5. Backward compatibility of random & sequential modes
    ds_rand = SmHyperGANData(
        root=root, split="train_v4", sampling="random", num_action_types=6,
        include_real_image=False, include_wrong_action=False, balanced_sampling=False, group_multimode_states=False,
    )
    br = ds_rand(4, generator=torch.Generator(device="cpu").manual_seed(0))
    assert "episode_reset" not in br and "episode_step" not in br and "episode_id" not in br
    assert ds_rand.state_dict() == {"cursor": 4}
    assert "episode_count" not in ds_rand.resume_identity()
    clear_sm_metadata_stores()


def test_real_train_v4_episode_stream_integrity_if_present() -> None:
    """Read-only smoke verification on real data/unjev/md train_v4 if available."""
    steps_file = Path("data/unjev/md/steps/train_v4.jsonl")
    if not steps_file.is_file():
        pytest.skip("data/unjev/md/steps/train_v4.jsonl not present")
    clear_sm_metadata_stores()
    ds = SmHyperGANData(
        root="data/unjev/md",
        split="train_v4",
        sampling="episode_stream",
        num_action_types=6,
        include_real_image=True,
        render_real_limit=0,
        include_wrong_action=False,
        include_alt_modes=False,
        history_len=4,
    )
    assert len(ds) == 130_884
    assert len(ds._episodes) == 47_743
    assert len(ds._multi_episode_ids) == 15_803
    assert max(len(ep) for ep in ds._episodes) == 34

    gen = torch.Generator(device="cpu").manual_seed(2)
    b64_0 = ds(64, generator=gen)
    b64_1 = ds(64, generator=gen)
    assert b64_0["episode_reset"].all().item() is True
    assert b64_0["action"].shape == (64, SM_ACTION_DIM_6)
    assert b64_0["real"].shape == (64, 1, 144, 144)
    # Multi-step slots must advance from step 0 -> step 1 with episode_reset=False
    advanced = ~b64_1["episode_reset"]
    assert int(advanced.sum().item()) > 0
    assert (b64_1["episode_step"][advanced] == 1).all().item() is True
    clear_sm_metadata_stores()


def test_fullres610_stream_context_backward_compat_zero_norm_and_fwad(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FullRes-610/609 backward compat (stream_context_dim=0), zero-norm & fwAD exactness (stream_context_dim>0)."""
    torch.manual_seed(1337)
    g_kw = dict(
        z_dim=32, num_action_types=6, attn_channels=16, vis_dim=64, txt_dim=64, ans_dim=64,
        d_model=64, num_heads=4, shared_ffn=64, routed_ffn=64, num_experts=4, moe_top_k=2,
        readout_layers=2, history_len=4, qk_softcap=0.0,
    )
    d_kw = dict(
        num_action_types=6, attn_channels=16, vis_dim=64, txt_dim=64, ans_dim=64,
        d_cond=64, d_trunk=96, num_heads=4, ffn_dim=192, history_len=4,
    )

    # 1. Backward compatibility when stream_context_dim=0 (default)
    g0 = UnjevSmHndlNoNormFullRes610Generator(**g_kw).eval()
    d0 = UnjevSmHndlNoNormFullRes609Critic(**d_kw).eval()
    assert g0.stream_context_dim == 0 and g0.seq_len == 610
    assert d0.stream_context_dim == 0 and d0.seq_len == 609
    assert not any("stream_ctx" in k for k in g0.state_dict())
    assert not any("stream_ctx" in k for k in d0.state_dict())

    z, a, v, t, m, ans = _make_tiny_qkv(bsz=3)
    pa = torch.zeros((3, 4, SM_ACTION_DIM_6))
    pm = torch.zeros((3, 4), dtype=torch.bool)
    with torch.no_grad():
        y_a = g0(z, a, v, t, m, ans, pa, pm)
        y_b = g0(z, a, v, t, m, ans, pa, pm, stream_context=None)
        s_a = d0(y_a, a, v, t, m, ans, pa, pm)
        s_b = d0(y_a, a, v, t, m, ans, pa, pm, stream_context=None)
    assert torch.equal(y_a, y_b) and torch.equal(s_a, s_b)
    with pytest.raises(ValueError, match="stream_context_dim=0"):
        g0(z, a, v, t, m, ans, pa, pm, stream_context=torch.zeros((3, 16)))
    with pytest.raises(ValueError, match="stream_context_dim=0"):
        d0(y_a, a, v, t, m, ans, pa, pm, stream_context=torch.zeros((3, 16)))

    # 2. stream_context_dim > 0: zero norms, 100% grad coverage, K-cloud, unbounded linear heads
    sc_dim = 32
    g_sc = UnjevSmHndlNoNormFullRes610Generator(**g_kw, stream_context_dim=sc_dim)
    d_sc = UnjevSmHndlNoNormFullRes609Critic(**d_kw, stream_context_dim=sc_dim)
    assert g_sc.seq_len == 611 and d_sc.seq_len == 610

    norm_types = (
        nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm,
        nn.InstanceNorm1d, nn.InstanceNorm2d, nn.RMSNorm,
    )
    assert [n for n, mod in g_sc.named_modules() if isinstance(mod, norm_types)] == []
    assert [n for n, mod in d_sc.named_modules() if isinstance(mod, norm_types)] == []

    z6, a6, v6, t6, m6, ans6 = _make_tiny_qkv(bsz=6, seed=1337)
    buf = RollingActionHistoryBuffer(history_len=4, num_action_types=6)
    buf.push(SmAction(type="click", x=0.4, y=0.6))
    buf.push(SmAction(type="type", text="ok", span_start=1, span_end=3))
    buf.push(SmAction(type="wait"))
    pa6, pm6 = buf.as_tensors(batch_size=6)
    sc1 = torch.randn((6, sc_dim))
    sc2 = sc1 + 2.5

    def _forbid(name: str):
        def _raise(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError(f"Forbidden norm called: {name}")
        return _raise

    with monkeypatch.context() as mp:
        for fn_name in ("layer_norm", "batch_norm", "group_norm", "instance_norm", "normalize", "rms_norm"):
            if hasattr(F, fn_name):
                mp.setattr(F, fn_name, _forbid(f"F.{fn_name}"))
        g_sc.zero_grad(set_to_none=True)
        d_sc.zero_grad(set_to_none=True)
        d_sc.clear_conditioning_cache()
        fake = g_sc(z6, a6, v6, t6, m6, ans6, pa6, pm6, stream_context=sc1)
        score = d_sc(fake, a6, v6, t6, m6, ans6, pa6, pm6, stream_context=sc1)
        score.sum().backward()

    assert [n for n, p in g_sc.named_parameters() if p.grad is None or float(p.grad.abs().max()) == 0.0] == []
    assert [n for n, p in d_sc.named_parameters() if p.grad is None or float(p.grad.abs().max()) == 0.0] == []

    # Sensitivity & scene cache invalidation when stream_context changes
    g_sc.eval()
    d_sc.eval()
    with torch.no_grad():
        f1 = g_sc(z6, a6, v6, t6, m6, ans6, pa6, pm6, stream_context=sc1)
        f2 = g_sc(z6, a6, v6, t6, m6, ans6, pa6, pm6, stream_context=sc2)
        assert float((f1 - f2).abs().max().item()) > 1e-4
        d_sc.clear_conditioning_cache()
        s1 = d_sc(f1, a6, v6, t6, m6, ans6, pa6, pm6, stream_context=sc1)
        # Must NOT return cached s1 when stream_context changes to sc2!
        s2 = d_sc(f1, a6, v6, t6, m6, ans6, pa6, pm6, stream_context=sc2)
        assert float((s1 - s2).abs().max().item()) > 1e-4

        # K=6 multi-particle cloud parity with chunking
        z_cloud = torch.randn((3, 6, 32))
        cloud = g_sc(z_cloud, a6[:3], v6[:3], t6[:3], m6[:3], ans6[:3], pa6[:3], pm6[:3], stream_context=sc1[:3])
        assert cloud.shape == (3, 6, SM_ACTION_DIM_6) and torch.isfinite(cloud).all()

        # Pure unbounded linear 10x scaling on all 6 G output heads
        g_lin = copy.deepcopy(g_sc).eval()
        o1 = g_lin(z6, a6, v6, t6, m6, ans6, pa6, pm6, stream_context=sc1)
        for head in (
            g_lin.action_type_head, g_lin.xy_linear_head, g_lin.scroll_head,
            g_lin.key_head, g_lin.span_start_linear, g_lin.span_end_linear,
        ):
            head.weight.mul_(10.0)
            if head.bias is not None:
                head.bias.mul_(10.0)
        o10 = g_lin(z6, a6, v6, t6, m6, ans6, pa6, pm6, stream_context=sc1)
        assert float((o10 - 10.0 * o1).abs().max().item()) < 1e-4

    # 3. Float64 fwAD JVP exactness + periodic repeat dedup parity on D with stream_context_dim > 0
    d64 = UnjevSmHndlNoNormFullRes609Critic(**d_kw, stream_context_dim=sc_dim).double().eval()
    _, a64, v64, t64, m64, ans64 = _make_tiny_qkv(bsz=2, dtype=torch.float64)
    pa64, pm64 = pa6[:2].double(), pm6[:2]
    sc64 = torch.randn((2, sc_dim), dtype=torch.float64)
    rng = torch.Generator().manual_seed(99)
    cand64 = torch.randn((2, SM_ACTION_DIM_6), generator=rng, dtype=torch.float64) * 1.2
    tang64 = torch.randn((2, SM_ACTION_DIM_6), generator=rng, dtype=torch.float64)

    d64.clear_conditioning_cache()
    with torch.no_grad():
        _ = d64(cand64, a64, v64, t64, m64, ans64, pa64, pm64, stream_context=sc64)
    with fwAD.dual_level():
        _, jvp_cached = fwAD.unpack_dual(
            d64(fwAD.make_dual(cand64, tang64), a64, v64, t64, m64, ans64, pa64, pm64, stream_context=sc64)
        )
    d64.clear_conditioning_cache()
    with fwAD.dual_level():
        _, jvp_cold = fwAD.unpack_dual(
            d64(fwAD.make_dual(cand64, tang64), a64, v64, t64, m64, ans64, pa64, pm64, stream_context=sc64)
        )
    assert float((jvp_cached - jvp_cold).abs().max().item()) < 1e-13

    cand64_req = cand64.clone().requires_grad_(True)
    g_rev = torch.autograd.grad(
        d64(cand64_req, a64, v64, t64, m64, ans64, pa64, pm64, stream_context=sc64).sum(), cand64_req
    )[0]
    jvp_rev = (g_rev * tang64).sum(dim=-1, keepdim=True)
    assert float((jvp_cold - jvp_rev).abs().max().item()) < 1e-11

    eps = 1e-6
    with torch.no_grad():
        fd = (
            d64(cand64 + eps * tang64, a64, v64, t64, m64, ans64, pa64, pm64, stream_context=sc64)
            - d64(cand64 - eps * tang64, a64, v64, t64, m64, ans64, pa64, pm64, stream_context=sc64)
        ) / (2.0 * eps)
    assert float((jvp_cold - fd).abs().max().item()) < 1e-8

    # Periodic repeat dedup when stream_context differs across halves MUST NOT collide!
    sc_diff = torch.cat((sc64, sc64 + 3.0), dim=0)
    with torch.no_grad():
        d64.clear_conditioning_cache()
        s_diff = d64(
            cand64.repeat(2, 1), a64.repeat(2, 1, 1), v64.repeat(2, 1, 1), t64.repeat(2, 1, 1),
            m64.repeat(2, 1), ans64.repeat(2, 1), pa64.repeat(2, 1, 1), pm64.repeat(2, 1),
            stream_context=sc_diff,
        )
        assert float((s_diff[:2] - s_diff[2:]).abs().max().item()) > 1e-4

    # 4. Full UnifiedV20 D-step + G-step (incl. penalty) at B=1 and B=4 with UnjevEpisodeMemoryModule + stream_context_dim > 0
    from particlegan import critic_g_step_mode
    from particlegan.optim.constraint_geometry import constraint_geometry_backward

    for b_pen in (1, 4):
        g_p = UnjevSmHndlNoNormFullRes610Generator(**g_kw, stream_context_dim=sc_dim)
        d_p = UnjevSmHndlNoNormFullRes609Critic(**d_kw, stream_context_dim=sc_dim)
        m_p = UnjevEpisodeMemoryModule(ans_dim=64, num_action_types=6, obs_dim=32, context_dim=sc_dim)
        recipe = get_recipe(
            "unified_v20",
            z_dim=32,
            num_particles=32,
            batch_size=b_pen,
            total_steps=5,
            rhbi_cond_ot_weight=0.0,
        )
        prior_p = recipe.make_prior()
        gan_p = recipe.make_loss()
        opt_g_p, opt_d_p = recipe.make_optimizers(nn.ModuleList([g_p, m_p]), d_p, prior_p)
        g_p._unified_v20_allow_multi_input = True
        spread_p = recipe.make_prior_regularizer(prior=prior_p)
        pen_p = recipe.make_critic_penalty(opt_d_p)
        bind_formulation_records(recipe, opt_d_p, gan_p, spread_p, generator=g_p)

        _, ap, vp, tp, mp_t, ansp = _make_tiny_qkv(bsz=b_pen, seed=100 + b_pen)
        pap = torch.zeros((b_pen, 4, SM_ACTION_DIM_6))
        pmp = torch.zeros((b_pen, 4), dtype=torch.bool)
        real_p = torch.zeros((b_pen, SM_ACTION_DIM_6))
        real_p[:, 0] = 1.0
        mem_st = m_p.initial_state(b_pen)

        for step_i in range(2):
            ep_rst = torch.full((b_pen,), step_i == 0, dtype=torch.bool)
            z_p, pids_p = prior_p.sample(b_pen)
            mo_p = m_p(ansp, pap, pmp, mem_state=mem_st, episode_reset=ep_rst)
            sc_p = mo_p["context"]
            mem_st = mo_p["next_mem_state"]
            assert not mem_st.requires_grad
            fake_p = g_p(z_p, ap, vp, tp, mp_t, ansp, pap, pmp, stream_context=sc_p)

            opt_d_p.zero_grad(set_to_none=True)
            d_r = d_p(real_p, ap, vp, tp, mp_t, ansp, pap, pmp, stream_context=sc_p.detach())
            d_f = d_p(fake_p.detach(), ap, vp, tp, mp_t, ansp, pap, pmp, stream_context=sc_p.detach())
            p_loss = invoke_critic_penalty(
                pen_p, d_p, real_p, fake_p.detach(), ap, vp, tp, mp_t, ansp, pap, pmp, sc_p.detach()
            )
            d_loss = gan_p.d_loss(d_r, d_f) + p_loss
            assert torch.isfinite(d_loss).all()
            d_loss.backward()
            assert d_p.stream_ctx_proj is not None and d_p.stream_ctx_proj.weight.grad is not None
            opt_d_p.step()

            with critic_g_step_mode(d_p):
                opt_g_p.zero_grad(set_to_none=True)
                d_r_g = d_p(real_p, ap, vp, tp, mp_t, ansp, pap, pmp, stream_context=sc_p.detach()).detach()
                d_f_g = d_p(fake_p, ap, vp, tp, mp_t, ansp, pap, pmp, stream_context=sc_p.detach())
                g_loss = gan_p.g_loss(d_f_g, d_r_g)
                tot_g = g_loss + spread_p(prior_p.z[pids_p.unique()])
                assert torch.isfinite(tot_g).all()
                if hasattr(opt_g_p, "set_sampled_rows"):
                    opt_g_p.set_sampled_rows(prior_p.z, pids_p)
                constraint_geometry_backward(tot_g, opt_g_p, (g_loss,))
                assert g_p.stream_ctx_proj is not None and g_p.stream_ctx_proj.weight.grad is not None
                assert m_p.ans_obs_proj.weight.grad is not None
                opt_g_p.step()


@pytest.mark.parametrize("memory_kind", ["causal_state", "fast_weight"])
def test_unjev_episode_memory_module_functional_isolation_and_grad(memory_kind: str) -> None:
    """Verify UnjevEpisodeMemoryModule has zero buffers/norms, exact pad invariance, slot isolation, and clean grads."""
    torch.manual_seed(42)
    mem = UnjevEpisodeMemoryModule(
        ans_dim=64,
        num_action_types=6,
        obs_dim=32,
        context_dim=48,
        memory_kind=memory_kind,
        decay=0.90,
        write_lr=0.35,
    )
    assert dict(mem.named_buffers()) == {}
    norm_types = (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm, nn.RMSNorm)
    assert [n for n, mod in mem.named_modules() if isinstance(mod, norm_types)] == []

    # 1. Exact 0.00e+00 pad invariance on masked prev_actions
    ans = torch.randn((4, 64))
    pa_clean = torch.zeros((4, 4, SM_ACTION_DIM_6))
    pa_poison = torch.full((4, 4, SM_ACTION_DIM_6), 999.0)
    pm_empty = torch.zeros((4, 4), dtype=torch.bool)
    with torch.no_grad():
        o_clean = mem(ans, pa_clean, pm_empty)
        o_poison = mem(ans, pa_poison, pm_empty)
    assert float((o_clean["context"] - o_poison["context"]).abs().max().item()) == 0.0
    assert torch.equal(o_clean["next_mem_state"], o_poison["next_mem_state"])

    # 2. Vectorized staggered episode_reset isolation across B=4 slots
    state_a = mem.initial_state(4)
    assert isinstance(state_a, torch.Tensor) and state_a.shape == (4, mem.state_dim)
    state_b = state_a.clone()
    ans1 = torch.randn((4, 64))
    ans2 = torch.randn((4, 64))
    out1 = mem(ans1, pa_clean, pm_empty, mem_state=state_a, episode_reset=torch.ones(4, dtype=torch.bool))
    state_a = out1["next_mem_state"]
    assert not state_a.requires_grad
    state_b = state_a.clone()

    # Step 2: reset ONLY slots [1, 3] in A; keep slots [0, 2] unreset -> must match unreset B bit-for-bit!
    reset_mask = torch.tensor([False, True, False, True], dtype=torch.bool)
    out2_a = mem(ans2, pa_clean, pm_empty, mem_state=state_a, episode_reset=reset_mask)
    out2_b = mem(ans2, pa_clean, pm_empty, mem_state=state_b, episode_reset=torch.zeros(4, dtype=torch.bool))
    assert torch.equal(out2_a["context"][0], out2_b["context"][0])
    assert torch.equal(out2_a["context"][2], out2_b["context"][2])
    assert torch.equal(out2_a["next_mem_state"][0], out2_b["next_mem_state"][0])
    assert torch.equal(out2_a["next_mem_state"][2], out2_b["next_mem_state"][2])
    # Reset slots [1, 3] must match a brand-new episode step on ans2!
    out2_fresh = mem(ans2, pa_clean, pm_empty, mem_state=None, episode_reset=torch.ones(4, dtype=torch.bool))
    assert torch.equal(out2_a["context"][1], out2_fresh["context"][1])
    assert torch.equal(out2_a["context"][3], out2_fresh["context"][3])

    # 3. `batch="batch"` fallback (stateless metric_evaluation_worker contract) + BF16 autocast grad flow
    out_stateless = mem(ans1, pa_clean, pm_empty, batch={"real": torch.zeros((4, 1))})
    assert out_stateless["context"].shape == (4, 48) and torch.isfinite(out_stateless["context"]).all()

    out_from_batch = mem(
        ans2, pa_clean, pm_empty,
        batch={"mem_state": state_a, "episode_reset": reset_mask},
    )
    assert torch.equal(out_from_batch["context"], out2_a["context"])

    # Gradient flow in fp32 & bf16 with detached next_mem_state
    for use_bf16 in (False, True):
        mem.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            res = mem(ans2, pa_clean, pm_empty, mem_state=state_a, episode_reset=reset_mask)
            loss = res["context"].float().pow(2).mean()
        assert torch.isfinite(loss)
        assert not res["next_mem_state"].requires_grad
        assert res["next_mem_state"].dtype == torch.float32
        loss.backward()
        assert mem.ans_obs_proj.weight.grad is not None and float(mem.ans_obs_proj.weight.grad.abs().max()) > 0.0


def test_arena_agent_eval_sm_holdout_and_sm_val_memory_threading(tmp_path: Path) -> None:
    """Verify ArenaAgent, eval_sm_holdout, and SmValEvaluator thread episode memory cleanly & match single-episode ref."""
    clear_sm_metadata_stores()
    clear_qkv_cache_stores()
    torch.manual_seed(123)

    g_kw = dict(
        z_dim=16, num_action_types=6, attn_channels=8, vis_dim=32, txt_dim=32, ans_dim=32,
        d_model=32, num_heads=2, shared_ffn=32, routed_ffn=32, num_experts=2, moe_top_k=1,
        readout_layers=1, history_len=4, qk_softcap=0.0, stream_context_dim=32,
    )
    d_kw = dict(
        num_action_types=6, attn_channels=8, vis_dim=32, txt_dim=32, ans_dim=32,
        d_cond=32, d_trunk=48, num_heads=2, ffn_dim=64, history_len=4, stream_context_dim=32,
    )
    gen = UnjevSmHndlNoNormFullRes610Generator(**g_kw).eval()
    crit = UnjevSmHndlNoNormFullRes609Critic(**d_kw).eval()
    mem = UnjevEpisodeMemoryModule(
        ans_dim=32, num_action_types=6, obs_dim=16, context_dim=32, memory_kind="causal_state"
    ).eval()

    class _DetPrior(nn.Module):
        def sample(self, n: int, generator: Any = None) -> tuple[torch.Tensor, None]:
            return torch.zeros((n, 16), dtype=torch.float32), None

    # 1. ArenaAgent functional memory threading + episode reset bit-exactness
    class _FixedObsEnc:
        def __init__(self) -> None:
            g = torch.Generator().manual_seed(9)
            m = torch.zeros((1, 64), dtype=torch.bool)
            m[:, :5] = True
            self._feats = {
                "attn_grid": torch.randn((1, 540, 8), generator=g),
                "h_vis_grid": torch.randn((1, 135, 32), generator=g),
                "h_txt": torch.randn((1, 64, 32), generator=g),
                "txt_mask": m,
                "h_ans": torch.randn((1, 32), generator=g),
            }

        def encode(self, img: Any, instruction: str, return_dtype=torch.float32, output_device="cpu"):
            return {k: v.to(device=output_device) for k, v in self._feats.items()}

    enc = _FixedObsEnc()
    agent = ArenaAgent(
        generator=gen, prior=_DetPrior(), encoder=enc, critic=crit, memory=mem,
        is_qkv=True, device="cpu", n_particles=4, rerank_critic=True, seed=7,
    )
    obs = ArenaObs(image_rgb=np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8), instruction="Click OK")
    agent.reset_episode(seed=7)
    a1 = agent.act(obs)
    ms_after_1 = agent._mem_state.clone()
    a2 = agent.act(obs)
    ms_after_2 = agent._mem_state.clone()
    assert isinstance(a1, ArenaAction) and isinstance(a2, ArenaAction)
    assert len(a1.particle_scores) == 4 and len(a2.particle_scores) == 4
    assert not torch.equal(ms_after_1, ms_after_2), "Expected mem_state to evolve across steps 1 -> 2"

    # Resetting episode must reproduce step 1 memory state & action bit-identically!
    agent.reset_episode(seed=7)
    a1_again = agent.act(obs)
    assert torch.equal(agent._mem_state, ms_after_1)
    assert a1_again.type == a1.type and a1_again.particle_scores == a1.particle_scores

    # 2. load_memory_component_from_bundle roundtrip (present vs absent)
    saved_bundle = {
        "components": {
            "memory": {
                "role": "auxiliary",
                "trainable": True,
                "factory": "unjev.hndl_models:UnjevEpisodeMemoryModule",
                "inputs": {"h_ans": "components.jev_features.h_ans", "batch": "batch"},
                "args": {"ans_dim": 32, "num_action_types": 6, "obs_dim": 16, "context_dim": 32},
            },
            "generator": {
                "role": "generator",
                "factory": "unjev.hndl_models:UnjevSmHndlNoNormFullRes610Generator",
                "inputs": {"z": "latent", "stream_context": "components.memory.context"},
                "args": g_kw,
            },
        },
        "model_states": {"memory": mem.state_dict()},
        "model_buffers": {"memory": {}},
    }
    assert detect_memory_component_name(saved_bundle, {"engine": {"args": {"memory_component": "memory"}}}) == "memory"
    loaded_mem, loaded_name = load_memory_component_from_bundle(saved_bundle, None, "cpu")
    assert loaded_name == "memory" and isinstance(loaded_mem, UnjevEpisodeMemoryModule)
    for k, v in mem.state_dict().items():
        assert torch.equal(loaded_mem.state_dict()[k], v)
    assert load_memory_component_from_bundle({"components": {"generator": {"inputs": {}}}}, None, "cpu") == (None, None)

    # 3. eval_sm_holdout.run_cached_offline_split & SmValEvaluator.evaluate_episodes batched vs B=1 parity!
    root, rows = _build_synthetic_episode_dataset(tmp_path, split="val_v4")
    n_rows = len(rows)
    cache_dir = root / "cache"
    cache_dir.mkdir(parents=True)
    tag = "tiny_qkv"
    shards_dir = cache_dir / f"{tag}_val_v4_shards"
    shards_dir.mkdir()
    g_cache = torch.Generator().manual_seed(321)
    save_file(
        {
            "attn_grid": torch.randn((n_rows, 540, 8), generator=g_cache).half(),
            "h_ans": torch.randn((n_rows, 32), generator=g_cache).half(),
            "row_to_img": torch.arange(n_rows, dtype=torch.int32),
            "row_to_txt": torch.zeros((n_rows,), dtype=torch.int32),
        },
        str(shards_dir / "rows_0000.safetensors"),
    )
    save_file(
        {"h_vis_grid": torch.randn((n_rows, 135, 32), generator=g_cache).half()},
        str(shards_dir / "vis_0000.safetensors"),
    )
    tm = torch.zeros((1, 64), dtype=torch.bool)
    tm[:, :5] = True
    save_file(
        {"h_txt": torch.randn((1, 64, 32), generator=g_cache).half(), "txt_mask": tm},
        str(shards_dir / "txt_0000.safetensors"),
    )
    (cache_dir / f"{tag}_val_v4.json").write_text(
        json.dumps(
            {
                "layout": QKV_SHARDED_LAYOUT,
                "num_rows": n_rows,
                "txt_dedup": True,
                "shards": [{"file": "rows_0000.safetensors", "row_start": 0, "vis_idx_offset": 0, "txt_idx_offset": 0}],
                "vis_shards": [{"file": "vis_0000.safetensors", "idx_start": 0}],
                "txt_shards": [{"file": "txt_0000.safetensors", "idx_start": 0}],
            }
        ),
        encoding="utf-8",
    )

    script_path = REPO_ROOT / "scripts" / "eval_sm_holdout.py"
    spec = importlib.util.spec_from_file_location("eval_sm_holdout_mem_test", script_path)
    assert spec is not None and spec.loader is not None
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    # Compare batched (B=4) vs single-episode (B=1) with deterministic zero prior -> must match exactly!
    res_b1 = eval_mod.run_cached_offline_split(
        "val_v4", rows, gen, _DetPrior(), crit, cache_dir,
        device=torch.device("cpu"), is_qkv=True, cache_tag=tag,
        n_particles=2, batch_size=1, verify_sha256=False, memory=mem,
    )
    res_b4 = eval_mod.run_cached_offline_split(
        "val_v4", rows, gen, _DetPrior(), crit, cache_dir,
        device=torch.device("cpu"), is_qkv=True, cache_tag=tag,
        n_particles=2, batch_size=4, verify_sha256=False, memory=mem,
    )
    assert res_b1["num_rows"] == n_rows and res_b4["num_rows"] == n_rows
    assert res_b1["k1"]["exact_step_match"] == pytest.approx(res_b4["k1"]["exact_step_match"])
    assert res_b1["k2_rerank"]["exact_step_match"] == pytest.approx(res_b4["k2_rerank"]["exact_step_match"])

    # SmValEvaluator.evaluate_episodes B=1 vs B=4 parity
    from unjev.vlm.qkv_encoder import JevQKVLookup

    ev = SmValEvaluator(root=root, unscale_gated_xy=False, report_horizon_buckets=True)
    lookup = JevQKVLookup(
        cache_dir=str(cache_dir), tag=tag, split="auto",
        resident_on_cuda=False, resident_on_cpu=False, verify_sha256=False,
    )
    m_b1 = ev.evaluate_episodes(gen, _DetPrior(), lookup, split="val_v4", memory=mem, batch_size=1, device="cpu")
    m_b4 = ev.evaluate_episodes(gen, _DetPrior(), lookup, split="val_v4", memory=mem, batch_size=4, device="cpu")
    for k in ("exact_step_match", "action_type_acc", "horizon_short_exact", "horizon_med_exact", "horizon_long_exact"):
        assert m_b1[k] == pytest.approx(m_b4[k])

    clear_qkv_cache_stores()
    clear_sm_metadata_stores()


def test_bakeoff_configs_apples_to_apples_structure_and_validation() -> None:
    """Audit all 4 bakeoff TOML configs for <=5k steps, apples-to-apples invariants, and HyperGAN validation."""
    from hypergan.model_file import resolve_inheritance

    cfg_dir = REPO_ROOT / "configs"
    paths = {
        "control": cfg_dir / "unjev_md_9b_bakeoff_hypergan_5k.toml",
        "stream_regime": cfg_dir / "unjev_md_9b_bakeoff_stream_regime_5k.toml",
        "stream_memory": cfg_dir / "unjev_md_9b_bakeoff_stream_memory_5k.toml",
        "b1_smoke": cfg_dir / "unjev_md_9b_bakeoff_stream_b1_smoke.toml",
    }
    resolved = {}
    for key, p in paths.items():
        assert p.is_file(), f"Missing bakeoff config {p}"
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
        resolved[key] = resolve_inheritance(raw, config_path=p)

    # All 4 configs must be <= 5,000 steps
    assert resolved["control"]["train"]["steps"] == 5000
    assert resolved["stream_regime"]["train"]["steps"] == 5000
    assert resolved["stream_memory"]["train"]["steps"] == 5000
    assert resolved["b1_smoke"]["train"]["steps"] == 50

    # Apples-to-apples invariants across Control, Arm A, Arm B
    for arm in ("control", "stream_regime", "stream_memory"):
        c = resolved[arm]
        assert c["train"]["batch_size"] == 64
        assert c["data"]["args"]["split"] == "train_v4"
        assert c["data"]["args"]["num_action_types"] == 6
        assert c["data"]["args"]["history_len"] == 4
        assert c["recipe"]["rhbi_cond_ot_weight"] == 0.0
        assert c["prior"]["z_dim"] == 128 and c["prior"]["num_particles"] == 16384
        assert c["networks"]["generator"]["args"]["d_model"] == 256
        assert c["networks"]["generator"]["args"]["qk_softcap"] == 0.0
        assert c["evaluations"]["sm_val"]["every"] == 500
        assert c["evaluations"]["sm_val"]["data"]["args"]["split"] == "val_v4"

    # Control vs Arm A vs Arm B exact differences
    assert "engine" not in resolved["control"]
    assert resolved["control"]["data"]["args"]["sampling"] == "random"
    assert resolved["control"]["networks"]["generator"]["args"].get("stream_context_dim", 0) == 0

    assert resolved["stream_regime"]["engine"]["name"] == "particlestream"
    assert resolved["stream_regime"]["engine"]["args"]["stream_recipe"] == "stateful_unified_v20"
    assert resolved["stream_regime"]["engine"]["args"]["target_key"] == "action"
    assert resolved["stream_regime"]["data"]["args"]["sampling"] == "episode_stream"
    assert "memory" not in resolved["stream_regime"]["networks"]
    assert resolved["stream_regime"]["networks"]["generator"]["args"].get("stream_context_dim", 0) == 0

    assert resolved["stream_memory"]["engine"]["name"] == "particlestream"
    assert resolved["stream_memory"]["engine"]["args"]["memory_component"] == "memory"
    assert resolved["stream_memory"]["data"]["args"]["sampling"] == "episode_stream"
    assert resolved["stream_memory"]["networks"]["memory"]["module"] == "unjev.hndl_models:UnjevEpisodeMemoryModule"
    assert resolved["stream_memory"]["networks"]["generator"]["args"]["stream_context_dim"] == 256
    assert resolved["stream_memory"]["networks"]["discriminator"]["args"]["stream_context_dim"] == 256
    assert resolved["stream_memory"]["networks"]["generator"]["inputs"]["stream_context"] == "memory.context"
    assert resolved["stream_memory"]["networks"]["discriminator"]["inputs"]["stream_context"] == "memory.context"
    assert resolved["stream_memory"]["networks"]["gen_cloud"]["inputs"]["stream_context"] == "memory.context"

    # Strict B=1 smoke config
    assert resolved["b1_smoke"]["train"]["batch_size"] == 1
    assert resolved["b1_smoke"]["sampling"]["count"] == 1
    assert resolved["b1_smoke"]["data"]["args"]["sampling"] == "episode_stream"
    assert resolved["b1_smoke"]["data"]["args"]["render_real_limit"] == 1
    assert resolved["b1_smoke"]["engine"]["args"]["memory_component"] == "memory"

    # Verify B=1 smoke config enters HyperGAN image_only preview budget cleanly (no 65k non-image warning)
    from hypergan.previews import MAX_ELEMENTS, preview_budget

    class _StubTrainer:
        config = {"sampling": {"count": 1, "comparison": []}}

    real_b1 = torch.zeros((1, 3, 192, 320), dtype=torch.float32)
    cnt, per_sample, budget, image_only = preview_budget(
        _StubTrainer(), {"real": real_b1}, {"row_id": torch.zeros((1,), dtype=torch.int64)}
    )
    assert cnt == 1 and per_sample > MAX_ELEMENTS and image_only is True and budget > per_sample

    # Validate Control TOML with installed HyperGAN CLI (Torch-free)
    res = subprocess.run(
        [sys.executable, "-m", "hypergan", "validate", str(paths["control"])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"hypergan validate failed on control config:\n{res.stdout}\n{res.stderr}"

    # When hypergan-particlestream plugin & pluggable Engine seam are installed, validate ALL 4 bakeoff TOMLs!
    if importlib.util.find_spec("hypergan_particlestream") is not None and importlib.util.find_spec("hypergan.engine") is not None:
        for key, p in paths.items():
            r_all = subprocess.run(
                [sys.executable, "-m", "hypergan", "validate", str(p)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_all.returncode == 0, f"hypergan validate failed on {key} ({p}):\n{r_all.stdout}\n{r_all.stderr}"


def test_end_to_end_stream_engine_train_resume_and_arena_load_cpu(tmp_path: Path) -> None:
    """End-to-end CPU integration test with HyperGAN-ParticleStream: B=1 & B=2 train, resume, sm_val, preview, ArenaAgent."""
    pytest.importorskip("hypergan_particlestream")
    pytest.importorskip("hypergan.engine")
    import hypergan as hg

    clear_sm_metadata_stores()
    clear_qkv_cache_stores()
    root = tmp_path / "md_e2e"
    (root / "steps").mkdir(parents=True)
    cache_dir = root / "cache"
    cache_dir.mkdir(parents=True)
    img_p = root / "frame.png"
    Image.new("RGB", (64, 40), (18, 24, 34)).save(img_p)

    rows: list[dict[str, Any]] = []
    rid = 0
    for ep_i in range(4):
        for st_i in range(3):
            act = SmAction(type="click", x=0.5, y=0.5).to_dict()
            rows.append(
                {
                    "row_id": rid,
                    "episode_id": f"ep_{ep_i}",
                    "step_idx": st_i,
                    "source": "pillar2_web",
                    "horizon_bucket": "med",
                    "instruction": "Click OK",
                    "image_path": str(img_p),
                    "action": act,
                    "valid_actions": [{"type": "click", "bbox": [0.4, 0.4, 0.6, 0.6]}],
                    "prev_actions": [act] if st_i > 0 else [],
                }
            )
            rid += 1

    for sp in ("train", "train_v4", "val_v4"):
        (root / "steps" / f"{sp}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        sdir = cache_dir / f"tiny_qkv_{sp}_shards"
        sdir.mkdir()
        save_file(
            {
                "attn_grid": torch.randn((len(rows), 540, 8)).half(),
                "h_ans": torch.randn((len(rows), 32)).half(),
                "row_to_img": torch.arange(len(rows), dtype=torch.int32),
                "row_to_txt": torch.zeros((len(rows),), dtype=torch.int32),
            },
            str(sdir / "rows_0000.safetensors"),
        )
        save_file({"h_vis_grid": torch.randn((len(rows), 135, 32)).half()}, str(sdir / "vis_0000.safetensors"))
        tm = torch.zeros((1, 64), dtype=torch.bool)
        tm[:, :4] = True
        save_file({"h_txt": torch.randn((1, 64, 32)).half(), "txt_mask": tm}, str(sdir / "txt_0000.safetensors"))
        (cache_dir / f"tiny_qkv_{sp}.json").write_text(
            json.dumps(
                {
                    "layout": QKV_SHARDED_LAYOUT,
                    "num_rows": len(rows),
                    "txt_dedup": True,
                    "shards": [{"file": "rows_0000.safetensors", "row_start": 0, "vis_idx_offset": 0, "txt_idx_offset": 0}],
                    "vis_shards": [{"file": "vis_0000.safetensors", "idx_start": 0}],
                    "txt_shards": [{"file": "txt_0000.safetensors", "idx_start": 0}],
                }
            ),
            encoding="utf-8",
        )

    class _StubEnc:
        def encode(self, img: Any, instr: str, return_dtype=torch.float32, output_device="cpu"):
            m = torch.zeros((1, 64), dtype=torch.bool)
            m[:, :4] = True
            return {
                "attn_grid": torch.randn((1, 540, 8), dtype=return_dtype),
                "h_vis_grid": torch.randn((1, 135, 32), dtype=return_dtype),
                "h_txt": torch.randn((1, 64, 32), dtype=return_dtype),
                "txt_mask": m,
                "h_ans": torch.randn((1, 32), dtype=return_dtype),
            }

    for bsz in (1, 2):
        toml_p = tmp_path / f"stream_e2e_b{bsz}.toml"
        run_d = tmp_path / f"run_e2e_b{bsz}"
        toml_p.write_text(
            f"""
format = "hypergan-model/1"
name = "unjev-stream-e2e-b{bsz}"
defaults = "particlestream:stateful_unified_v20"

[engine]
name = "particlestream"

[engine.args]
stream_recipe = "stateful_unified_v20"
prior_manipulator = "none"
memory_component = "memory"
mem_state_key = "mem_state"
target_key = "action"
episode_reset_key = "episode_reset"
episode_id_key = "episode_id"
online_predict = true
online_predict_use_ema = false

[recipe]
rhbi_cond_ot_weight = 0.0

[data]
factory = "unjev.sm_bridge:SmHyperGANData"
args = {{ root = "{root}", split = "train_v4", num_action_types = 6, sampling = "episode_stream", preview_width = 64, preview_height = 40, include_real_image = true, include_wrong_action = false, include_alt_modes = false, render_real_limit = 0, hard_negatives = false, balanced_sampling = false, group_multimode_states = false, history_len = 4 }}

[prior]
kind = "particles"
z_dim = 16
num_particles = 32
initialization_seed = 2

[networks.jev_features]
role = "auxiliary"
trainable = false
inputs = {{ row_id = "batch.row_id" }}
module = "unjev.vlm.qkv_encoder:JevQKVLookup"
args = {{ cache_dir = "{cache_dir}", tag = "tiny_qkv", split = "auto", resident_on_cuda = false, resident_on_cpu = false, verify_sha256 = false }}

[networks.memory]
role = "auxiliary"
trainable = true
inputs = {{ h_ans = "jev_features.h_ans", prev_actions = "batch.prev_actions", prev_mask = "batch.prev_mask", batch = "batch" }}
module = "unjev.hndl_models:UnjevEpisodeMemoryModule"
args = {{ ans_dim = 32, num_action_types = 6, obs_dim = 16, context_dim = 32, memory_kind = "causal_state", decay = 0.90, write_lr = 0.35 }}

[networks.generator]
role = "generator"
inputs = {{ z = "latent", attn_grid = "jev_features.attn_grid", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask", h_ans = "jev_features.h_ans", prev_actions = "batch.prev_actions", prev_mask = "batch.prev_mask", stream_context = "memory.context" }}
module = "unjev.hndl_models:UnjevSmHndlNoNormFullRes610Generator"
args = {{ z_dim = 16, num_action_types = 6, attn_channels = 8, vis_dim = 32, txt_dim = 32, ans_dim = 32, d_model = 32, num_heads = 2, shared_ffn = 32, routed_ffn = 32, num_experts = 2, moe_top_k = 1, readout_layers = 1, history_len = 4, qk_softcap = 0.0, stream_context_dim = 32 }}

[networks.discriminator]
role = "critic"
inputs = {{ candidate = "candidate", attn_grid = "jev_features.attn_grid", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask", h_ans = "jev_features.h_ans", prev_actions = "batch.prev_actions", prev_mask = "batch.prev_mask", stream_context = "memory.context" }}
module = "unjev.hndl_models:UnjevSmHndlNoNormFullRes609Critic"
args = {{ num_action_types = 6, attn_channels = 8, vis_dim = 32, txt_dim = 32, ans_dim = 32, d_cond = 32, d_trunk = 48, num_heads = 2, ffn_dim = 64, history_len = 4, stream_context_dim = 32 }}

[networks.preview_pred]
role = "auxiliary"
trainable = false
inputs = {{ action = "generator", row_id = "batch.row_id", txt_mask = "jev_features.txt_mask" }}
module = "unjev.sm_bridge:SmActionOverlayPreview"
args = {{ root = "{root}", preview_width = 64, preview_height = 40, unscale_gated_xy = false }}

[networks.cloud_latents]
role = "auxiliary"
trainable = false
inputs = {{ latent = "latent" }}
module = "unjev.hypergan_bridge:ParticleCloudLatents"
args = {{ num_particles = 4, seed = 10001 }}

[networks.gen_cloud]
role = "auxiliary"
reuse = "generator"
inputs = {{ z = "cloud_latents", attn_grid = "jev_features.attn_grid", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask", h_ans = "jev_features.h_ans", prev_actions = "batch.prev_actions", prev_mask = "batch.prev_mask", stream_context = "memory.context" }}

[networks.preview_cloud]
role = "auxiliary"
trainable = false
inputs = {{ action = "generator", cloud_actions = "gen_cloud", row_id = "batch.row_id", txt_mask = "jev_features.txt_mask" }}
module = "unjev.sm_bridge:SmParticleCloudPreview"
args = {{ root = "{root}", preview_width = 64, preview_height = 40, unscale_gated_xy = false }}

[[losses]]
type = "adversarial"
critic = "discriminator"
weight = 1.0
penalty = 1.0
real = "batch.action"
fake = "generator"

[[losses]]
type = "prior"

[train]
steps = 2
batch_size = {bsz}
seed = 0
device = "cpu"
precision = "float32"
initialization = "constructor"
ema = 0.99

[run]
checkpoint_every = 2
preview_every = 2
progress_every = 1

[checkpoints]
keep_last = 2
keep_best = false
export_bundle = "on_eval"

[sampling]
count = {bsz}
seed = 10000
output = "preview_pred"
comparison = [
  {{ label = "Agent Pred", binding = "preview_pred" }},
  {{ label = "Cloud", binding = "preview_cloud" }},
]

[metrics]
preset = "standard"
every_steps = 1

[evaluations.sm_val]
factory = "unjev.sm_bridge:SmValEvaluator"
output = "generator"
inputs = {{ generated = "generated", reference = "reference", txt_mask = "jev_features.txt_mask" }}
every = 2
timeout = 120
on_error = "fail"
on_busy = "skip"
device = "cpu"
samples = 4
batch_size = 2
seed = 34002

[evaluations.sm_val.args]
root = "{root}"
unscale_gated_xy = false
report_horizon_buckets = true

[evaluations.sm_val.data]
factory = "unjev.sm_bridge:SmHyperGANData"
args = {{ root = "{root}", split = "val_v4", num_action_types = 6, sampling = "sequential", preview_width = 64, preview_height = 40, include_real_image = false, include_wrong_action = false, include_alt_modes = false, history_len = 4 }}
""".strip()
            + "\n",
            encoding="utf-8",
        )
        model = hg.load(toml_p)
        run = hg.train(model, run_dir=run_d, devices="cpu")
        assert run.path == run_d
        resumed = hg.resume(run_d, steps=3, devices="cpu")
        assert resumed.path == run_d

        agent = ArenaAgent.from_run(
            run_d,
            checkpoint="latest",
            device="cpu",
            n_particles=2,
            rerank_critic=True,
            encoder=_StubEnc(),
        )
        assert agent.memory is not None and agent.meta["has_memory"] is True
        obs = ArenaObs(image_rgb=np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8), instruction="Click OK")
        act1 = agent.act(obs)
        ms1 = agent._mem_state.clone()
        act2 = agent.act(obs)
        assert isinstance(act1, ArenaAction) and isinstance(act2, ArenaAction)
        assert not torch.equal(ms1, agent._mem_state)

    clear_qkv_cache_stores()
    clear_sm_metadata_stores()

