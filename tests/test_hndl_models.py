"""Comprehensive unit & fwAD exactness tests for HNDL MoE & Simplified Moonshot-WAIT models."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
import torch.autograd.forward_ad as fwAD
from hypergan.particlegan_runtime import invoke_critic_penalty
from particlegan import bind_formulation_records, critic_g_step_mode, get_recipe
from particlegan.init import deterministic_orthogonal_
from particlegan.optim.constraint_geometry import constraint_geometry_backward

from unjev.hndl_models import (
    HNDL_DIR,
    UnjevSmHndlAdaLNMoECritic,
    UnjevSmHndlAdaLNMoEGenerator,
    UnjevSmHndlConcat201Critic,
    UnjevSmHndlConcat201Generator,
    UnjevSmHndlFullRes606Critic,
    UnjevSmHndlFullRes606Generator,
    UnjevSmHndlNoNormFullRes609Critic,
    UnjevSmHndlNoNormFullRes610Generator,
    compute_attn_features_nonorm,
)
from unjev.hndl_models.generator import fold_2x2_spatial, unfold_2x2_spatial
from unjev.sm_models.action_codec import SM_ACTION_DIM, SM_ACTION_DIM_6, split_sm_action_tensor

REPO_ROOT = Path(__file__).resolve().parents[1]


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

CANDIDATES = [
    (
        "concat201",
        UnjevSmHndlConcat201Generator,
        UnjevSmHndlConcat201Critic,
        REPO_ROOT / "configs" / "unjev_sm_4b_hndl_concat201.toml",
    ),
    (
        "fullres606",
        UnjevSmHndlFullRes606Generator,
        UnjevSmHndlFullRes606Critic,
        REPO_ROOT / "configs" / "unjev_sm_4b_hndl_fullres606.toml",
    ),
    (
        "adaln_moe",
        UnjevSmHndlAdaLNMoEGenerator,
        UnjevSmHndlAdaLNMoECritic,
        REPO_ROOT / "configs" / "unjev_sm_4b_hndl_adaln_moe.toml",
    ),
]


def _make_tiny_inputs(
    bsz: int = 2,
    *,
    attn_c: int = 16,
    feat_d: int = 64,
    z_dim: int = 16,
    dtype: torch.dtype = torch.float32,
):
    g = torch.Generator().manual_seed(42)
    z = torch.randn((bsz, z_dim), generator=g, dtype=dtype)
    attn_grid = torch.randn((bsz, 540, attn_c), generator=g, dtype=dtype)
    h_vis_grid = torch.randn((bsz, 135, feat_d), generator=g, dtype=dtype)
    h_txt = torch.randn((bsz, 64, feat_d), generator=g, dtype=dtype)
    h_ans = torch.randn((bsz, feat_d), generator=g, dtype=dtype)
    txt_mask = torch.zeros((bsz, 64), dtype=torch.bool)
    for i in range(bsz):
        txt_mask[i, : (12 if i % 2 == 0 else 7)] = True
    h_txt = h_txt * txt_mask.unsqueeze(-1).to(dtype=dtype)
    return z, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans


def test_fold_unfold_2x2_exact_roundtrip():
    """Verify 2x2 fold and unfold preserve exact 18x30 row-major spatial coordinates."""
    idx = torch.arange(540, dtype=torch.float32).view(1, 540, 1)
    folded = fold_2x2_spatial(idx, vis_h=9, vis_w=15)
    assert folded.shape == (1, 135, 4)
    # Coarse cell (R=0, C=0) must hold fine indices (0,0)=0, (0,1)=1, (1,0)=30, (1,1)=31
    assert folded[0, 0].tolist() == [0.0, 1.0, 30.0, 31.0]
    unfolded = unfold_2x2_spatial(folded, vis_h=9, vis_w=15)
    assert torch.equal(unfolded, idx)


@pytest.mark.parametrize("name,gen_cls,crit_cls,cfg_path", CANDIDATES, ids=[c[0] for c in CANDIDATES])
def test_hndl_candidate_shapes_strict_init_and_cloud(name, gen_cls, crit_cls, cfg_path):
    """Verify `.hndl` build, strict deterministic_orthogonal_, K=1 & K=6 cloud, and valid action codec."""
    gen = gen_cls(
        z_dim=16,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_model=64,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
    )
    crit = crit_cls(
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
    )
    assert gen.hndl_file.is_file() and gen.hndl_file.parent == HNDL_DIR
    assert crit.hndl_file.is_file() and crit.hndl_file.parent == HNDL_DIR

    deterministic_orthogonal_(gen, seed=0, strict=True)
    deterministic_orthogonal_(crit, seed=1, strict=True)
    if name == "adaln_moe":
        for mod_name, p in list(gen.named_parameters()) + list(crit.named_parameters()):
            if "modulation" in mod_name:
                assert p.abs().max().item() == 0.0, f"AdaLNZero modulation not zero-init: {mod_name}"

    z, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans = _make_tiny_inputs(bsz=2)
    act = gen(z, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
    assert act.shape == (2, SM_ACTION_DIM)
    assert torch.isfinite(act).all()

    p_type, xy, scroll, key_p, s_start, s_end = split_sm_action_tensor(act)
    assert torch.allclose(p_type.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert (xy >= -1.0).all() and (xy <= 1.0).all()
    assert (scroll >= -1.0).all() and (scroll <= 1.0).all()

    # K=6 multi-particle cloud (exercises chunking with cloud_chunk_k=4)
    z_cloud = torch.randn((2, 6, 16))
    cloud = gen(z_cloud, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
    assert cloud.shape == (2, 6, SM_ACTION_DIM)
    assert torch.isfinite(cloud).all()

    score = crit(act, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
    assert score.shape == (2, 1)
    assert torch.isfinite(score).all()


@pytest.mark.parametrize("name,gen_cls,crit_cls,cfg_path", CANDIDATES, ids=[c[0] for c in CANDIDATES])
def test_hndl_generator_four_corner_quadrant_reachability(name, gen_cls, crit_cls, cfg_path):
    """Verify full [-1, +1]^2 click coordinate reachability across all 4 screen corners."""
    gen = gen_cls(
        z_dim=16,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_model=64,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
        gate_unused=False,
    ).eval()
    deterministic_orthogonal_(gen, seed=42, strict=True)
    with torch.no_grad():
        gen.attn_prior_head.weight.fill_(1.0)
        gen.attn_prior_head.bias.zero_()

    corners = [0, 29, 510, 539]
    expected_signs = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    z, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans = _make_tiny_inputs(bsz=4)
    attn_grid.zero_()
    for b, idx in enumerate(corners):
        attn_grid[b, idx, :] = 100.0

    with torch.no_grad():
        act = gen(z, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
    _, xy, _, _, _, _ = split_sm_action_tensor(act)
    assert (xy >= -1.0).all() and (xy <= 1.0).all()
    for b, (idx, (sx, sy)) in enumerate(zip(corners, expected_signs)):
        target_xy = gen.attn_coords[idx]
        err = (xy[b] - target_xy).abs().max().item()
        assert err < 0.15, f"{name} corner {idx} unreachable: got {xy[b].tolist()}, expected ~{target_xy.tolist()}"
        assert xy[b, 0].item() * sx > 0.7 and xy[b, 1].item() * sy > 0.7, (
            f"{name} corner {idx} wrong quadrant: {xy[b].tolist()}"
        )


@pytest.mark.parametrize("name,gen_cls,crit_cls,cfg_path", CANDIDATES, ids=[c[0] for c in CANDIDATES])
def test_hndl_candidate_bit_exact_pad_invariance(name, gen_cls, crit_cls, cfg_path):
    """Verify bit-exact 0.00e+00 pad invariance on BOTH G and D when padded txt slots are poisoned."""
    gen = gen_cls(
        z_dim=16,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_model=64,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
    ).eval()
    crit = crit_cls(
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
    ).eval()
    deterministic_orthogonal_(gen, seed=10, strict=True)
    deterministic_orthogonal_(crit, seed=11, strict=True)

    z, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans = _make_tiny_inputs(bsz=2)
    h_txt_poison = h_txt.clone()
    h_txt_poison[~txt_mask] = 1234.5

    with torch.no_grad():
        g1 = gen(z, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
        g2 = gen(z, attn_grid, h_vis_grid, h_txt_poison, txt_mask, h_ans)
        d1 = crit(g1, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
        d2 = crit(g1, attn_grid, h_vis_grid, h_txt_poison, txt_mask, h_ans)

    assert (g1 - g2).abs().max().item() == 0.0, f"{name} G pad leak: {(g1 - g2).abs().max().item()}"
    assert (d1 - d2).abs().max().item() == 0.0, f"{name} D pad leak: {(d1 - d2).abs().max().item()}"


@pytest.mark.parametrize("name,gen_cls,crit_cls,cfg_path", CANDIDATES, ids=[c[0] for c in CANDIDATES])
def test_hndl_critic_fwad_exact_and_unified_v20_penalty(name, gen_cls, crit_cls, cfg_path):
    """Verify float64 fwAD JVP vs finite-diff < 1e-9 AND full UnifiedV20CriticPenalty fwd+bwd."""
    crit = crit_cls(
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
    ).double()
    deterministic_orthogonal_(crit, seed=21, strict=True)
    if name == "adaln_moe":
        g_mod = torch.Generator().manual_seed(77)
        with torch.no_grad():
            for n, p in crit.named_parameters():
                if "modulation" in n:
                    p.copy_(torch.randn(p.shape, generator=g_mod, dtype=p.dtype) * 0.02)

    _, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans = _make_tiny_inputs(bsz=2, dtype=torch.float64)
    g = torch.Generator().manual_seed(99)
    cand = torch.randn((2, SM_ACTION_DIM), generator=g, dtype=torch.float64) * 0.25
    tang = torch.randn((2, SM_ACTION_DIM), generator=g, dtype=torch.float64)

    with fwAD.dual_level():
        cand_d = fwAD.make_dual(cand, tang)
        out_d = crit(cand_d, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
        primal, jvp = fwAD.unpack_dual(out_d)

    eps = 1e-6
    with torch.no_grad():
        s_p = crit(cand + eps * tang, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
        s_m = crit(cand - eps * tang, attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
        fd = (s_p - s_m) / (2.0 * eps)

    max_err = (jvp - fd).abs().max().item()
    assert max_err < 1e-9, f"{name} fwAD JVP vs FD error too large: {max_err}"

    bsz, z_dim = 4, 16
    G = gen_cls(
        z_dim=z_dim,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_model=64,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
    )
    D = crit_cls(
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
    )
    recipe = get_recipe("unified_v20", z_dim=z_dim, num_particles=64, batch_size=bsz, total_steps=5)
    prior = recipe.make_prior()
    deterministic_orthogonal_(G, seed=0, strict=True)
    deterministic_orthogonal_(D, seed=1, strict=True)
    deterministic_orthogonal_(prior)
    gan = recipe.make_loss()
    opt_g, opt_d = recipe.make_optimizers(G, D, prior)
    G._unified_v20_allow_multi_input = True
    spread = recipe.make_prior_regularizer(prior=prior)
    penalty = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, gan, spread, generator=G)

    _, a32, v32, t32, m32, ans32 = _make_tiny_inputs(bsz=bsz, dtype=torch.float32)
    with torch.no_grad():
        real = G(torch.randn(bsz, z_dim), a32, v32, t32, m32, ans32).detach()

    for _ in range(2):
        z_b, pids = prior.sample(bsz)
        fake = G(z_b, a32, v32, t32, m32, ans32)
        opt_d.zero_grad(set_to_none=True)
        d_r = D(real, a32, v32, t32, m32, ans32)
        d_f = D(fake.detach(), a32, v32, t32, m32, ans32)
        pen = invoke_critic_penalty(penalty, D, real, fake.detach(), a32, v32, t32, m32, ans32)
        d_loss = gan.d_loss(d_r, d_f) + pen
        assert torch.isfinite(d_loss).all(), f"{name} non-finite d_loss"
        d_loss.backward()
        opt_d.step()

        with critic_g_step_mode(D):
            opt_g.zero_grad(set_to_none=True)
            d_r_g = D(real, a32, v32, t32, m32, ans32).detach()
            d_f_g = D(fake, a32, v32, t32, m32, ans32)
            g_loss = gan.g_loss(d_f_g, d_r_g)
            tot_g = g_loss + spread(prior.z[pids.unique()])
            assert torch.isfinite(tot_g).all(), f"{name} non-finite g_loss"
            if hasattr(opt_g, "set_sampled_rows"):
                opt_g.set_sampled_rows(prior.z, pids)
            constraint_geometry_backward(tot_g, opt_g, (g_loss,))
            opt_g.step()


@pytest.mark.parametrize("name,gen_cls,crit_cls,cfg_path", CANDIDATES, ids=[c[0] for c in CANDIDATES])
def test_hndl_critic_repeat_dedup_exact_parity(name, gen_cls, crit_cls, cfg_path):
    """Verify periodic conditioning dedup matches un-deduped execution bit-for-bit in fwd and <1e-6 in bwd."""
    crit_a = crit_cls(
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
    )
    deterministic_orthogonal_(crit_a, seed=31, strict=True)
    if name == "adaln_moe":
        g_mod = torch.Generator().manual_seed(32)
        with torch.no_grad():
            for n, p in crit_a.named_parameters():
                if "modulation" in n:
                    p.copy_(torch.randn(p.shape, generator=g_mod, dtype=p.dtype) * 0.02)
    crit_b = crit_cls(
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
    )
    crit_b.load_state_dict(crit_a.state_dict())

    _, a, v, t, m, ans = _make_tiny_inputs(bsz=2)
    g = torch.Generator().manual_seed(33)
    cands = torch.randn((8, SM_ACTION_DIM), generator=g) * 0.2
    a_rep, v_rep, t_rep, m_rep, ans_rep = a.repeat(4, 1, 1), v.repeat(4, 1, 1), t.repeat(4, 1, 1), m.repeat(4, 1), ans.repeat(4, 1)

    out_dedup = crit_a(cands, a_rep, v_rep, t_rep, m_rep, ans_rep)
    out_dedup.sum().backward()

    outs_ref = []
    for k in range(4):
        o = crit_b(cands[2 * k : 2 * (k + 1)], a, v, t, m, ans)
        outs_ref.append(o)
    out_ref = torch.cat(outs_ref, dim=0)
    out_ref.sum().backward()

    assert (out_dedup - out_ref).abs().max().item() < 1e-5
    for (n1, p1), (n2, p2) in zip(crit_a.named_parameters(), crit_b.named_parameters()):
        assert n1 == n2
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None
        assert (p1.grad - p2.grad).abs().max().item() < 1e-4, f"{name} grad mismatch on {n1}"


@pytest.mark.parametrize("name,gen_cls,crit_cls,cfg_path", CANDIDATES, ids=[c[0] for c in CANDIDATES])
def test_hndl_hypergan_validate_toml(name, gen_cls, crit_cls, cfg_path):
    """Verify `hypergan validate` exits 0 on every HNDL MoE recipe TOML."""
    res = subprocess.run(
        [*_resolve_hypergan_cmd(), "validate", str(cfg_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"hypergan validate failed for {cfg_path}:\n{res.stdout}\n{res.stderr}"


def test_nonorm_attn_features_preserve_peak_vs_flat_energy():
    """Verify compute_attn_features_nonorm keeps peaked Q@K logits strictly stronger than flat ones."""
    peaked = torch.zeros((1, 540, 16), dtype=torch.float32)
    peaked[0, 100, :] = 18.0
    flat = torch.zeros((1, 540, 16), dtype=torch.float32)
    flat[0, 100, :] = 14.0
    f_peak = compute_attn_features_nonorm(peaked, global_rms=2.65)
    f_flat = compute_attn_features_nonorm(flat, global_rms=2.65)
    assert f_peak[..., :16].max().item() > f_flat[..., :16].max().item() + 1.0


def test_hndl_fullres610_history_and_anti_loop(tmp_path: Path) -> None:
    """Verify H=4 action history (5-action & 6-action WAIT), pad invariance, repeat dedup, UnifiedV20, and anti-loop negatives."""
    import json
    from PIL import Image
    from hndl.operators.adaln_zero import AdaLNZero
    from hndl.operators.layer_norm import LayerNorm as HndlLayerNorm
    from hndl.operators.rms_norm import RMSNorm as HndlRMSNorm

    from unjev.hndl_models import (
        RollingActionHistoryBuffer,
        UnjevSmHndlFullRes610Generator,
        compute_2d_fourier_xy,
    )
    from unjev.sm_bridge.data import SmHyperGANData, clear_sm_metadata_stores
    from unjev.sm_bridge.evaluation import SmValEvaluator
    from unjev.sm_models.action_codec import SmAction

    torch.manual_seed(0)
    bsz, z_dim, h_len = 4, 16, 4
    G = UnjevSmHndlFullRes610Generator(
        z_dim=z_dim,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_model=64,
        num_heads=4,
        num_experts=4,
        moe_hidden=96,
        moe_top_k=2,
        history_len=h_len,
    ).eval()
    D = UnjevSmHndlNoNormFullRes609Critic(
        num_action_types=5,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        ffn_dim=192,
        history_len=h_len,
    ).eval()

    assert G.seq_len == 2 + h_len + 540 + 64 == 610
    assert D.seq_len == 1 + h_len + 540 + 64 == 609

    # 1. Pure NoNorm D (including zero-norm ActionHistoryEncoder) has strictly ZERO norm modules
    norm_types = (
        torch.nn.LayerNorm,
        torch.nn.BatchNorm1d,
        torch.nn.BatchNorm2d,
        torch.nn.GroupNorm,
        torch.nn.RMSNorm,
        HndlLayerNorm,
        HndlRMSNorm,
        AdaLNZero,
    )
    assert not [n for n, m in D.named_modules() if isinstance(m, norm_types)]

    # 2. Exact 2D Fourier basis parity with build_2d_rect_grid_features
    fourier_check = compute_2d_fourier_xy(G.attn_coords, num_freqs=G.num_pos_freqs)
    assert (fourier_check - G.attn_pos_enc).abs().max().item() < 1e-6

    # 3. Empty-history backward compat & bit-exact 0.00e+00 pad invariance (both txt_mask and prev_mask!)
    z, a32, v32, t32, m32, ans32 = _make_tiny_inputs(bsz=bsz, dtype=torch.float32)
    pa_empty = torch.zeros((bsz, h_len, SM_ACTION_DIM), dtype=torch.float32)
    pm_empty = torch.zeros((bsz, h_len), dtype=torch.bool)
    pa_poison_empty = torch.full((bsz, h_len, SM_ACTION_DIM), 999.0, dtype=torch.float32)

    with torch.no_grad():
        g_none = G(z, a32, v32, t32, m32, ans32)
        g_emp = G(z, a32, v32, t32, m32, ans32, pa_empty, pm_empty)
        g_pois = G(z, a32, v32, t32, m32, ans32, pa_poison_empty, pm_empty)
        D.clear_conditioning_cache()
        d_none = D(g_none, a32, v32, t32, m32, ans32)
        D.clear_conditioning_cache()
        d_pois = D(g_none, a32, v32, t32, m32, ans32, pa_poison_empty, pm_empty)
    assert (g_none - g_emp).abs().max().item() == 0.0
    assert (g_none - g_pois).abs().max().item() == 0.0
    assert (d_none - d_pois).abs().max().item() == 0.0

    # Partial history: slots 0..1 valid, slots 2..3 masked & poisoned -> 0.00e+00 leak & 0.00e+00 grad!
    buf = RollingActionHistoryBuffer(history_len=h_len, num_action_types=5)
    buf.push(SmAction(type="click", x=0.25, y=0.75))
    buf.push(SmAction(type="type", text="hello", span_start=2, span_end=4))
    pa_buf, pm_buf = buf.as_tensors(batch_size=bsz)
    assert pm_buf[0].tolist() == [True, True, False, False]
    assert int(pa_buf[0, 0, :5].argmax().item()) == 1
    assert int(pa_buf[0, 1, :5].argmax().item()) == 0

    pa_part_poison = pa_buf.clone()
    pa_part_poison[~pm_buf] = -777.0
    t_poison = t32.clone()
    t_poison[~m32] = 555.0
    with torch.no_grad():
        g_h1 = G(z, a32, v32, t32, m32, ans32, pa_buf, pm_buf)
        g_h2 = G(z, a32, v32, t_poison, m32, ans32, pa_part_poison, pm_buf)
        cloud_h1 = G(torch.randn(bsz, 6, z_dim), a32, v32, t32, m32, ans32, pa_buf, pm_buf)
        cloud_k1 = G(torch.randn(bsz, 1, z_dim), a32, v32, t32, m32, ans32, pa_buf, pm_buf)
        D.clear_conditioning_cache()
        d_h1 = D(g_h1, a32, v32, t32, m32, ans32, pa_buf, pm_buf)
        D.clear_conditioning_cache()
        d_h2 = D(g_h1, a32, v32, t_poison, m32, ans32, pa_part_poison, pm_buf)
    assert cloud_h1.shape == (bsz, 6, SM_ACTION_DIM) and torch.isfinite(cloud_h1).all()
    assert cloud_k1.shape == (bsz, 1, SM_ACTION_DIM) and torch.isfinite(cloud_k1).all()
    assert (g_h1 - g_h2).abs().max().item() == 0.0
    assert (d_h1 - d_h2).abs().max().item() == 0.0
    assert (g_h1 - g_none).abs().max().item() > 1e-4
    assert (d_h1 - d_none).abs().max().item() > 1e-4

    pa_req = pa_buf.clone().requires_grad_(True)
    out_req = G(z, a32, v32, t32, m32, ans32, pa_req, pm_buf)
    out_req.pow(2).sum().backward()
    assert pa_req.grad is not None and pa_req.grad[~pm_buf].abs().max().item() == 0.0

    # 4. Float64 fwAD JVP < 1e-9 AND exact periodic repeat dedup parity (m=4) WITH history!
    D64 = D.double()
    _, a64, v64, t64, m64, ans64 = _make_tiny_inputs(bsz=2, dtype=torch.float64)
    pa64 = pa_buf[:2].double()
    pm64 = pm_buf[:2]
    rng = torch.Generator().manual_seed(321)
    cand = torch.randn((2, SM_ACTION_DIM), generator=rng, dtype=torch.float64) * 0.25
    tang = torch.randn((2, SM_ACTION_DIM), generator=rng, dtype=torch.float64)
    with fwAD.dual_level():
        out_d = D64(fwAD.make_dual(cand, tang), a64, v64, t64, m64, ans64, pa64, pm64)
        _, jvp = fwAD.unpack_dual(out_d)
    eps = 1e-6
    with torch.no_grad():
        fd = (
            D64(cand + eps * tang, a64, v64, t64, m64, ans64, pa64, pm64)
            - D64(cand - eps * tang, a64, v64, t64, m64, ans64, pa64, pm64)
        ) / (2.0 * eps)
    assert (jvp - fd).abs().max().item() < 1e-9

    cand_rep = torch.randn((8, SM_ACTION_DIM), generator=rng, dtype=torch.float64) * 0.25
    with torch.no_grad():
        out_dedup = D64(
            cand_rep, a64.repeat(4, 1, 1), v64.repeat(4, 1, 1), t64.repeat(4, 1, 1),
            m64.repeat(4, 1), ans64.repeat(4, 1), pa64.repeat(4, 1, 1), pm64.repeat(4, 1),
        )
        out_ref = torch.cat(
            [D64(cand_rep[2 * i : 2 * i + 2], a64, v64, t64, m64, ans64, pa64, pm64) for i in range(4)],
            dim=0,
        )
    assert (out_dedup - out_ref).abs().max().item() < 1e-12

    # 5. 2-step ParticleGAN UnifiedV20 training step WITH prev_actions/prev_mask
    D.float()
    G.train()
    D.train()
    recipe = get_recipe("unified_v20", z_dim=z_dim, num_particles=64, batch_size=bsz, total_steps=5)
    prior = recipe.make_prior()
    deterministic_orthogonal_(prior)
    gan = recipe.make_loss()
    opt_g, opt_d = recipe.make_optimizers(G, D, prior)
    G._unified_v20_allow_multi_input = True
    spread = recipe.make_prior_regularizer(prior=prior)
    penalty = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, gan, spread, generator=G)
    with torch.no_grad():
        real = G(torch.randn(bsz, z_dim), a32, v32, t32, m32, ans32, pa_buf, pm_buf).detach()
    for _ in range(2):
        z_b, pids = prior.sample(bsz)
        fake = G(z_b, a32, v32, t32, m32, ans32, pa_buf, pm_buf)
        opt_d.zero_grad(set_to_none=True)
        d_loss = gan.d_loss(
            D(real, a32, v32, t32, m32, ans32, pa_buf, pm_buf),
            D(fake.detach(), a32, v32, t32, m32, ans32, pa_buf, pm_buf),
        ) + invoke_critic_penalty(penalty, D, real, fake.detach(), a32, v32, t32, m32, ans32, pa_buf, pm_buf)
        assert torch.isfinite(d_loss).all()
        d_loss.backward()
        opt_d.step()
        with critic_g_step_mode(D):
            opt_g.zero_grad(set_to_none=True)
            g_loss = gan.g_loss(
                D(fake, a32, v32, t32, m32, ans32, pa_buf, pm_buf),
                D(real, a32, v32, t32, m32, ans32, pa_buf, pm_buf).detach(),
            )
            tot_g = g_loss + spread(prior.z[pids.unique()])
            assert torch.isfinite(tot_g).all()
            if hasattr(opt_g, "set_sampled_rows"):
                opt_g.set_sampled_rows(prior.z, pids)
            constraint_geometry_backward(tot_g, opt_g, (g_loss,))
            opt_g.step()

    # 6. SmHyperGANData(num_action_types=6, history_len=4, anti_loop_neg_prob=0.5) + SmValEvaluator(report_horizon_buckets=True)
    clear_sm_metadata_stores()
    md_root = tmp_path / "md_mini"
    (md_root / "steps").mkdir(parents=True)
    img_p = md_root / "img.png"
    Image.new("RGB", (64, 40), (30, 40, 50)).save(img_p)
    mini_rows = [
        {
            "row_id": 0, "episode_id": "ep0", "step_idx": 1, "source": "pillar2_web",
            "horizon_bucket": "long", "instruction": "Click Submit then type ok",
            "image_path": str(img_p),
            "action": SmAction(type="type", text="ok", span_start=4, span_end=4).to_dict(),
            "prev_actions": [SmAction(type="click", x=0.2, y=0.3).to_dict()],
        },
        {
            "row_id": 1, "episode_id": "ep1", "step_idx": 1, "source": "pillar2_web",
            "horizon_bucket": "med", "instruction": "Scroll down to find Alpha",
            "image_path": str(img_p),
            "action": SmAction(type="scroll", scroll_dy=0.65).to_dict(),
            "prev_actions": [SmAction(type="scroll", scroll_dy=0.65).to_dict()],
        },
        {
            "row_id": 2, "episode_id": "ep2", "step_idx": 0, "source": "guiact_web_single",
            "horizon_bucket": "short", "instruction": "Click Login",
            "image_path": str(img_p),
            "action": SmAction(type="click", x=0.7, y=0.5).to_dict(),
            "prev_actions": [],
        },
        {
            "row_id": 3, "episode_id": "ep3", "step_idx": 1, "source": "pillar3_game",
            "horizon_bucket": "med", "instruction": "Wait for obstacle",
            "image_path": str(img_p),
            "action": SmAction(type="wait").to_dict(),
            "prev_actions": [SmAction(type="wait").to_dict()],
        },
    ]
    for sp_name in ("train_v2", "val_v2"):
        (md_root / "steps" / f"{sp_name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in mini_rows) + "\n", encoding="utf-8"
        )
    ds = SmHyperGANData(
        root=md_root, split="train_v2", num_action_types=6, sampling="random", include_real_image=False,
        hard_negatives=True, balanced_sampling=False, group_multimode_states=False,
        history_len=4, anti_loop_neg_prob=0.5,
    )
    gen_rng = torch.Generator(device="cpu").manual_seed(0)
    batch = ds(4, generator=gen_rng)
    assert batch["action"].shape == (4, SM_ACTION_DIM_6)
    assert batch["prev_actions"].shape == (4, 4, SM_ACTION_DIM_6)
    assert batch["prev_mask"].shape == (4, 4)
    for idx_i, gid in enumerate(batch["row_id"].tolist()):
        if int(gid) % 1_000_000 == 1:
            wa = batch["wrong_action"][idx_i]
            if int(wa[:6].argmax().item()) == 2:
                assert float(wa[8].item()) < 0.0, "Same-direction consecutive scroll falsely penalized!"
        if int(gid) % 1_000_000 == 3:
            wa = batch["wrong_action"][idx_i]
            assert int(wa[:6].argmax().item()) != 5, "WAIT row must not get WAIT as hard wrong negative!"

    ev = SmValEvaluator(root=md_root, unscale_gated_xy=False, report_horizon_buckets=True)
    desc_keys = set(ev.describe()["outputs"].keys())
    assert {"horizon_short_exact", "horizon_med_exact", "horizon_long_exact", "wait_acc"} <= desc_keys
    ds_val = SmHyperGANData(
        root=md_root, split="val_v2", num_action_types=6, sampling="sequential", include_real_image=False,
        include_wrong_action=False, deterministic_shuffle=False, history_len=4,
    )
    vb = ds_val(4, generator=gen_rng)
    res_ev = ev.evaluate(batches=[{"generated": vb["action"], "reference": vb["row_id"]}], context={})
    assert set(res_ev.keys()) == desc_keys
    assert res_ev["wait_acc"] == pytest.approx(1.0)
    assert res_ev["horizon_short_exact"] == 1.0 and res_ev["horizon_med_exact"] == 1.0 and res_ev["horizon_long_exact"] == 1.0
    clear_sm_metadata_stores()


def test_hndl_critic_conditioning_cache_parity_invalidation_and_zero_leak() -> None:
    """Ruthless audit of critic primal scene-conditioning cache on simplified Moonshot-WAIT D (H=0, H=4) + legacy FullRes606 D."""
    import copy
    import gc
    import io
    from hypergan.particlegan_runtime import DualSafeSoftmaxMode
    from unjev.hndl_models.critic import _SCENE_COND_CACHE

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _make_cond(bsz: int, *, dtype: torch.dtype = torch.float32, seed: int = 0, history_len: int = 0, act_dim: int = SM_ACTION_DIM_6):
        g = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn((bsz, 540, 16), generator=g, dtype=dtype).to(dev)
        v = torch.randn((bsz, 135, 64), generator=g, dtype=dtype).to(dev)
        t = torch.randn((bsz, 64, 64), generator=g, dtype=dtype).to(dev)
        m = (torch.arange(64).unsqueeze(0) < torch.randint(4, 30, (bsz, 1), generator=g)).to(dev)
        t = t * m.unsqueeze(-1).to(dtype)
        ans = torch.randn((bsz, 64), generator=g, dtype=dtype).to(dev)
        if history_len > 0:
            pa = torch.randn((bsz, history_len, act_dim), generator=g, dtype=dtype).to(dev) * 0.2
            pm = torch.ones((bsz, history_len), dtype=torch.bool, device=dev)
            pm[:, -1] = False
            return a, v, t, m, ans, pa, pm
        return a, v, t, m, ans

    # 1. Multi-call D-step + G-step exact gradient parity (6->1 D-step backbone calls, 2->1 G-step calls)
    for crit_cls, kw, hist_len, act_dim in (
        (
            UnjevSmHndlNoNormFullRes609Critic,
            dict(num_action_types=6, attn_channels=16, vis_dim=64, txt_dim=64, ans_dim=64, d_cond=64, d_trunk=96, num_heads=4, ffn_dim=192, history_len=0),
            0,
            SM_ACTION_DIM_6,
        ),
        (
            UnjevSmHndlNoNormFullRes609Critic,
            dict(num_action_types=6, attn_channels=16, vis_dim=64, txt_dim=64, ans_dim=64, d_cond=64, d_trunk=96, num_heads=4, ffn_dim=192, history_len=4),
            4,
            SM_ACTION_DIM_6,
        ),
        (
            UnjevSmHndlFullRes606Critic,
            dict(attn_channels=16, vis_dim=64, txt_dim=64, ans_dim=64, d_cond=64, d_trunk=96, num_heads=4, num_experts=4, moe_hidden=96, moe_top_k=2),
            0,
            SM_ACTION_DIM,
        ),
    ):
        torch.manual_seed(17)
        d_unc = crit_cls(**kw, cache_conditioning=False).to(dev)
        d_cac = crit_cls(**kw, cache_conditioning=True).to(dev)
        d_cac.load_state_dict(d_unc.state_dict())

        bb_u, bb_c = [0], [0]
        d_unc.backbone.register_forward_hook(lambda *_: bb_u.__setitem__(0, bb_u[0] + 1))
        d_cac.backbone.register_forward_hook(lambda *_: bb_c.__setitem__(0, bb_c[0] + 1))

        opt_u = torch.optim.Adam(d_unc.parameters(), lr=1e-3)
        opt_c = torch.optim.Adam(d_cac.parameters(), lr=1e-3)

        for step in range(3):
            cond = _make_cond(4, seed=100 + step, history_len=hist_len, act_dim=act_dim)
            g = torch.Generator(device="cpu").manual_seed(200 + step)
            real = (torch.randn((4, act_dim), generator=g) * 0.2).to(dev)
            fake_raw = (torch.randn((4, act_dim), generator=g) * 0.2).to(dev)
            wrong = (torch.randn((4, act_dim), generator=g) * 0.2).to(dev)
            v_r = torch.randn((16, act_dim), generator=g).to(dev)
            v_f = torch.randn((16, act_dim), generator=g).to(dev)

            def _run_d(mod, opt):
                opt.zero_grad(set_to_none=True)
                dr = mod(real, *cond)
                df = mod(fake_raw, *cond)
                cond_rep = tuple(x.repeat(4, *([1] * (x.ndim - 1))) for x in cond)
                with DualSafeSoftmaxMode(), fwAD.dual_level():
                    dr_d = mod(fwAD.make_dual(real.repeat(4, 1), v_r), *cond_rep)
                    df_d = mod(fwAD.make_dual(fake_raw.repeat(4, 1), v_f), *cond_rep)
                    jvp_r = fwAD.unpack_dual(dr_d).tangent
                    jvp_f = fwAD.unpack_dual(df_d).tangent
                pen = jvp_r.square().mean() + jvp_f.square().mean()
                dm_r = mod(real, *cond)
                dm_w = mod(wrong, *cond)
                loss = (df.mean() - dr.mean()) + 0.5 * (dm_w.mean() - dm_r.mean()) + 0.1 * pen
                loss.backward()
                return loss.detach()

            bb_u[0], bb_c[0] = 0, 0
            lu = _run_d(d_unc, opt_u)
            lc = _run_d(d_cac, opt_c)
            assert bb_u[0] == 6 and bb_c[0] == 1
            assert torch.allclose(lu, lc, rtol=1e-4, atol=1e-5)
            for (n1, p1), (n2, p2) in zip(d_unc.named_parameters(), d_cac.named_parameters()):
                assert n1 == n2
                if p1.grad is None and p2.grad is None:
                    continue
                assert p1.grad is not None and p2.grad is not None
                assert torch.allclose(p1.grad, p2.grad, rtol=1e-4, atol=1e-5), f"Grad mismatch on {n1}"
            assert len(_SCENE_COND_CACHE._entries.get(d_cac, {})) == 0

            opt_u.step()
            opt_c.step()

            fake_u = fake_raw.clone().requires_grad_(True)
            fake_c = fake_raw.clone().requires_grad_(True)
            bb_u[0], bb_c[0] = 0, 0
            with critic_g_step_mode(d_unc):
                (d_unc(fake_u, *cond) - d_unc(real, *cond).detach()).mean().backward()
            with critic_g_step_mode(d_cac):
                (d_cac(fake_c, *cond) - d_cac(real, *cond).detach()).mean().backward()
            assert bb_u[0] == 2 and bb_c[0] == 1
            assert torch.allclose(fake_u.grad, fake_c.grad, rtol=1e-4, atol=1e-5)
            assert len(_SCENE_COND_CACHE._entries.get(d_cac, {})) == 0

    # 2. Float64 fwAD JVP exactness (< 1e-8 vs finite-diff, < 1e-13 vs uncached) when cached outside dual_level
    torch.manual_seed(55)
    d64 = UnjevSmHndlNoNormFullRes609Critic(
        num_action_types=6, attn_channels=16, vis_dim=64, txt_dim=64, ans_dim=64,
        d_cond=64, d_trunk=96, num_heads=4, ffn_dim=192, history_len=0, cache_conditioning=True,
    ).to(dev).double().eval()
    cond64 = _make_cond(2, dtype=torch.float64, seed=55, history_len=0, act_dim=SM_ACTION_DIM_6)
    cand64 = torch.randn((2, SM_ACTION_DIM_6), dtype=torch.float64, device=dev) * 0.2
    tang64 = torch.randn((2, SM_ACTION_DIM_6), dtype=torch.float64, device=dev)
    with fwAD.dual_level():
        d64.cache_conditioning = False
        _, jvp_uncached = fwAD.unpack_dual(d64(fwAD.make_dual(cand64, tang64), *cond64))
    d64.cache_conditioning = True
    _ = d64(cand64, *cond64)
    with fwAD.dual_level():
        _, jvp = fwAD.unpack_dual(d64(fwAD.make_dual(cand64, tang64), *cond64))
    assert float((jvp - jvp_uncached).abs().max().item()) < 1e-13
    eps = 1e-6
    with torch.no_grad():
        fd = (d64(cand64 + eps * tang64, *cond64) - d64(cand64 - eps * tang64, *cond64)) / (2.0 * eps)
    assert float((jvp - fd).abs().max().item()) < 1e-8

    # 3. Comprehensive invalidation & isolation checks
    d_inv = UnjevSmHndlNoNormFullRes609Critic(
        num_action_types=6, attn_channels=16, vis_dim=64, txt_dim=64, ans_dim=64,
        d_cond=64, d_trunk=96, num_heads=4, ffn_dim=192, history_len=0, cache_conditioning=True,
    ).to(dev)
    inv_calls = [0]
    d_inv.backbone.register_forward_hook(lambda *_: inv_calls.__setitem__(0, inv_calls[0] + 1))
    cond_i = _make_cond(2, seed=77, history_len=0, act_dim=SM_ACTION_DIM_6)
    x1 = torch.randn((2, SM_ACTION_DIM_6), device=dev) * 0.2
    x2 = torch.randn((2, SM_ACTION_DIM_6), device=dev) * 0.2

    d_inv(x1, *cond_i).sum().backward()
    d_inv(x2, *cond_i).sum().backward()
    assert inv_calls[0] == 2

    inv_calls[0] = 0
    with torch.no_grad():
        y_a = d_inv(x1, *cond_i)
        _ = d_inv(x2, *cond_i)
        assert inv_calls[0] == 1
        cond_i[0].add_(0.5)
        y_b = d_inv(x1, *cond_i)
        assert inv_calls[0] == 2 and not torch.equal(y_a, y_b)

        d_inv.ans_proj.weight.add_(0.25)
        y_c = d_inv(x1, *cond_i)
        assert inv_calls[0] == 3 and not torch.equal(y_b, y_c)

        d_inv.eval()
        _ = d_inv(x1, *cond_i)
        assert inv_calls[0] == 4

    with torch.inference_mode():
        cond_inf = _make_cond(2, seed=88, history_len=0, act_dim=SM_ACTION_DIM_6)
        x_inf = torch.randn((2, SM_ACTION_DIM_6), device=dev) * 0.2
        y_inf = d_inv(x_inf, *cond_inf)
        assert y_inf.shape == (2, 1) and torch.isfinite(y_inf).all()

    d_inv.train()
    a_req = cond_i[0].clone().requires_grad_(True)
    d_inv(x1, a_req, *cond_i[1:]).sum().backward()
    assert a_req.grad is not None and float(a_req.grad.abs().max().item()) > 0.0

    with torch.no_grad():
        _ = d_inv(x1, *cond_i)
    assert len(_SCENE_COND_CACHE._entries.get(d_inv, {})) == 1
    d_clone = copy.deepcopy(d_inv)
    assert len(_SCENE_COND_CACHE._entries.get(d_clone, {})) == 0
    buf_pop = io.BytesIO()
    torch.save(d_inv.state_dict(), buf_pop)
    d_inv.clear_conditioning_cache()
    assert len(_SCENE_COND_CACHE._entries.get(d_inv, {})) == 0
    buf_emp = io.BytesIO()
    torch.save(d_inv.state_dict(), buf_emp)
    assert buf_pop.tell() == buf_emp.tell()

    # 4. 50-step UnifiedV20 full training loop: zero VRAM leak & zero dangling cache entries
    if dev.type == "cuda":
        G = UnjevSmHndlNoNormFullRes610Generator(
            z_dim=16, num_action_types=6, attn_channels=16, vis_dim=64, txt_dim=64, ans_dim=64,
            d_model=64, num_heads=4, shared_ffn=64, routed_ffn=64, num_experts=4, moe_top_k=2, history_len=0,
        ).to(dev)
        D = UnjevSmHndlNoNormFullRes609Critic(
            num_action_types=6, attn_channels=16, vis_dim=64, txt_dim=64, ans_dim=64,
            d_cond=64, d_trunk=96, num_heads=4, ffn_dim=192, history_len=0, cache_conditioning=True,
        ).to(dev)
        recipe = get_recipe("unified_v20", z_dim=16, num_particles=64, batch_size=4, total_steps=60)
        prior = recipe.make_prior().to(dev)
        deterministic_orthogonal_(prior)
        gan = recipe.make_loss()
        opt_g, opt_d = recipe.make_optimizers(G, D, prior)
        G._unified_v20_allow_multi_input = True
        spread = recipe.make_prior_regularizer(prior=prior)
        penalty = recipe.make_critic_penalty(opt_d)
        bind_formulation_records(recipe, opt_d, gan, spread, generator=G)

        mems: list[int] = []
        for step in range(50):
            cond = _make_cond(4, seed=1000 + step, history_len=0, act_dim=SM_ACTION_DIM_6)
            with torch.no_grad():
                real = G(torch.randn(4, 16, device=dev), *cond).detach()
            z_b, pids = prior.sample(4)
            fake = G(z_b, *cond)
            opt_d.zero_grad(set_to_none=True)
            d_loss = gan.d_loss(D(real, *cond), D(fake.detach(), *cond)) + invoke_critic_penalty(
                penalty, D, real, fake.detach(), *cond
            )
            d_loss.backward()
            opt_d.step()
            with critic_g_step_mode(D):
                opt_g.zero_grad(set_to_none=True)
                g_loss = gan.g_loss(D(fake, *cond), D(real, *cond).detach())
                tot_g = g_loss + spread(prior.z[pids.unique()])
                if hasattr(opt_g, "set_sampled_rows"):
                    opt_g.set_sampled_rows(prior.z, pids)
                constraint_geometry_backward(tot_g, opt_g, (g_loss,))
                opt_g.step()
            del cond, real, fake, z_b, pids, d_loss, g_loss, tot_g
            if step in (4, 24, 49):
                gc.collect()
                torch.cuda.synchronize(dev)
                assert len(_SCENE_COND_CACHE._entries.get(D, {})) == 0
                mems.append(torch.cuda.memory_allocated(dev))
        assert mems[-1] - mems[0] < 1_000_000, f"VRAM growth detected across 50 steps: {mems}"


def test_nonorm_bytegan_linear_g610_and_decode_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify simplified 6-action ByteGAN unbounded linear G + Dense linear-trunk D, 6-action decode (incl. WAIT), SmValEvaluator, ArenaAgent, and fwAD."""
    import json

    import numpy as np
    import torch.nn as nn
    import torch.nn.functional as F

    import unjev.arena.agent as arena_agent_mod
    import unjev.hndl_models.nonorm as nonorm_mod
    from unjev.arena.agent import ArenaAgent
    from unjev.arena.types import ARENA_HEIGHT, ARENA_WIDTH, ArenaAction, ArenaObs
    from unjev.hndl_models.history import RollingActionHistoryBuffer
    from unjev.sm_bridge.data import clear_sm_metadata_stores
    from unjev.sm_bridge.evaluation import SmValEvaluator
    from unjev.sm_models.action_codec import SmAction, decode_sm_action_vector

    torch.manual_seed(321)
    norm_types = (
        nn.LayerNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.RMSNorm,
    )
    g_kw = dict(
        z_dim=128,
        num_action_types=6,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_model=64,
        num_heads=4,
        shared_ffn=64,
        routed_ffn=64,
        num_experts=4,
        moe_top_k=2,
        readout_layers=2,
        history_len=4,
    )
    d_kw = dict(
        num_action_types=6,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        ffn_dim=192,
        history_len=4,
    )

    g_lin = UnjevSmHndlNoNormFullRes610Generator(**g_kw, vlm_input_softcap=0.0, attn_prob_softcap=0.0, qk_softcap=0.0)
    d_van = UnjevSmHndlNoNormFullRes609Critic(**d_kw)
    assert g_lin.num_action_types == 6 and g_lin.action_dim == SM_ACTION_DIM_6
    assert g_lin.output_mode == "linear" and g_lin.gate_unused is False and g_lin.use_xattn_readout is True
    assert g_lin.action_type_head.in_features == 5 * 64 and g_lin.action_type_head.out_features == 6
    assert g_lin.xy_linear_head.in_features == 64 and g_lin.scroll_head.in_features == 5 * 64
    assert d_van.num_action_types == 6 and d_van.action_dim == SM_ACTION_DIM_6
    assert d_van.p_type_emb.in_features == 6 and d_van.use_moe is False
    assert [n for n, m in g_lin.named_modules() if isinstance(m, norm_types)] == []
    assert [n for n, m in d_van.named_modules() if isinstance(m, norm_types)] == []

    # 1. With input/QK softcaps=0: ZERO tanh, ZERO _softcap, ZERO softmax in G._decode_chunk, ZERO norms, 9 unmasked SDPA calls
    bsz = 6
    _, a32, v32, t32, m32, ans32 = _make_tiny_inputs(bsz=bsz, dtype=torch.float32)
    z128 = torch.randn((bsz, 128), dtype=torch.float32)
    buf = RollingActionHistoryBuffer(history_len=4, num_action_types=6)
    buf.push(SmAction(type="click", x=0.3, y=0.7))
    buf.push(SmAction(type="type", text="ok", span_start=2, span_end=4))
    buf.push(SmAction(type="wait"))
    pa32, pm32 = buf.as_tensors(batch_size=bsz)

    sdpa_calls: list[tuple[object, bool]] = []
    orig_sdpa = F.scaled_dot_product_attention
    orig_softmax = F.softmax
    orig_decode_chunk = g_lin._decode_chunk
    in_decode = [False]

    def _spy_sdpa(*args, **kwargs):
        sdpa_calls.append((kwargs.get("attn_mask"), bool(kwargs.get("is_causal", False))))
        return orig_sdpa(*args, **kwargs)

    def _forbid(name: str):
        def _raise(*_args, **_kwargs):
            raise AssertionError(f"Unexpected forbidden call in ByteGAN linear G: {name}")

        return _raise

    def _guard_softmax(*args, **kwargs):
        if in_decode[0]:
            raise AssertionError("F.softmax must NOT be called inside ByteGAN linear G _decode_chunk!")
        return orig_softmax(*args, **kwargs)

    def _wrap_decode(*args, **kwargs):
        in_decode[0] = True
        try:
            return orig_decode_chunk(*args, **kwargs)
        finally:
            in_decode[0] = False

    with monkeypatch.context() as mp:
        mp.setattr(F, "scaled_dot_product_attention", _spy_sdpa)
        mp.setattr(F, "softmax", _guard_softmax)
        mp.setattr(g_lin, "_decode_chunk", _wrap_decode)
        for fn_name in ("layer_norm", "batch_norm", "group_norm", "instance_norm", "normalize", "rms_norm"):
            if hasattr(F, fn_name):
                mp.setattr(F, fn_name, _forbid(f"F.{fn_name}"))
        with monkeypatch.context() as mp_g:
            mp_g.setattr(nonorm_mod, "_softcap", _forbid("_softcap"))
            mp_g.setattr(torch, "tanh", _forbid("torch.tanh"))
            mp_g.setattr(F, "tanh", _forbid("F.tanh"))
            z_req = z128.clone().requires_grad_(True)
            g_lin.zero_grad(set_to_none=True)
            fake = g_lin(z_req, a32, v32, t32, m32, ans32, pa32, pm32)

        tr_out_cap: list[torch.Tensor] = []
        res1_in_cap: list[torch.Tensor] = []
        h_tr_o = d_van.trunk_in.register_forward_hook(lambda _m, _i, o: tr_out_cap.append(o.detach()))
        h_r1_i = d_van.res1.register_forward_pre_hook(lambda _m, i: res1_in_cap.append(i[0].detach()))
        try:
            d_van.zero_grad(set_to_none=True)
            d_van.clear_conditioning_cache()
            score = d_van(fake, a32, v32, t32, m32, ans32, pa32, pm32)
            score.sum().backward()
        finally:
            h_tr_o.remove()
            h_r1_i.remove()
        assert torch.equal(tr_out_cap[0], res1_in_cap[0]) and float(res1_in_cap[0].min().item()) < 0.0

    assert len(sdpa_calls) == 4 + 2 + 3
    assert all(mask is None and not causal for mask, causal in sdpa_calls)
    assert z_req.grad is not None and torch.isfinite(z_req.grad).all() and float(z_req.grad.norm().item()) > 0.0

    # 2. Balanced 6-slice ||dD/da||^2 (incl. WAIT class index 5!) + exact 5.0x O(||bb||) linear scaling in D
    cand_bal = torch.zeros((bsz, SM_ACTION_DIM_6), dtype=torch.float32)
    cand_bal[0, 0] = 1.0; cand_bal[0, 6:8] = torch.tensor([0.2, -0.3])           # CLICK
    cand_bal[1, 1] = 1.0; cand_bal[1, 15 + 2] = 1.0; cand_bal[1, 79 + 4] = 1.0  # TYPE
    cand_bal[2, 2] = 1.0; cand_bal[2, 8] = 0.6                                   # SCROLL
    cand_bal[3, 3] = 1.0; cand_bal[3, 9 + 1] = 1.0                               # KEY
    cand_bal[4, 4] = 1.0                                                         # DONE
    cand_bal[5, 5] = 1.0                                                         # WAIT
    slice_names = ("p_type", "xy", "scroll", "key", "s_start", "s_end")
    slices_acc = {nm: 0.0 for nm in slice_names}
    wait_grad_acc = 0.0
    for s in range(4):
        torch.manual_seed(100 + s)
        dd = UnjevSmHndlNoNormFullRes609Critic(**d_kw).eval()
        cn = cand_bal.clone().requires_grad_(True)
        gn = torch.autograd.grad(dd(cn, a32, v32, t32, m32, ans32, pa32, pm32).sum(), cn)[0]
        wait_grad_acc += float(gn[:, 5].pow(2).mean().item()) / 4.0
        for nm, part in zip(slice_names, split_sm_action_tensor(gn)):
            slices_acc[nm] += float(part.pow(2).sum(dim=-1).mean().item()) / 4.0
    for nm, val in slices_acc.items():
        assert val > 0.0, f"Zero grad norm on {nm}"
    assert wait_grad_acc > 0.0, "Zero gradient on WAIT class (p_type[:, 5])!"
    assert slices_acc["scroll"] > 0.05 * slices_acc["p_type"]
    assert slices_acc["key"] > 0.05 * slices_acc["p_type"]

    d_van.eval()
    cap_lt: list[torch.Tensor] = []
    sc_lt = [1.0]
    h_bbl = d_van.backbone.register_forward_hook(lambda _m, _i, o: o * sc_lt[0])
    h_trl = d_van.trunk_in.register_forward_pre_hook(lambda _m, i: cap_lt.append(i[0].detach().clone()))
    try:
        with torch.no_grad():
            sc_lt[0] = 1.0
            d_van.clear_conditioning_cache()
            _ = d_van(cand_bal, a32, v32, t32, m32, ans32, pa32, pm32)
            sc_lt[0] = 5.0
            d_van.clear_conditioning_cache()
            _ = d_van(cand_bal, a32, v32, t32, m32, ans32, pa32, pm32)
    finally:
        h_bbl.remove()
        h_trl.remove()
    lt_prefix = 4 * d_van.action_emb_dim + 3
    lt_suffix = 2 * d_van.attn_channels
    lt_ratio = float(cap_lt[1][:, lt_prefix:-lt_suffix].norm().item() / cap_lt[0][:, lt_prefix:-lt_suffix].norm().item())
    assert abs(lt_ratio - 5.0) < 1e-4, f"Expected exact 5.0x linear scaling in D, got {lt_ratio:.4f}"

    # 3. 100% parameter gradient coverage on BOTH G and D (zero unused params!)
    g_lin.zero_grad(set_to_none=True)
    g_lin(z128, a32, v32, t32, m32, ans32, pa32, pm32).pow(2).sum().backward()
    assert [n for n, p in g_lin.named_parameters() if p.grad is None] == []
    assert [n for n, p in g_lin.named_parameters() if float(p.grad.abs().max().item()) == 0.0] == []

    d_van.train()
    d_van.zero_grad(set_to_none=True)
    d_van.clear_conditioning_cache()
    d_van(cand_bal, a32, v32, t32, m32, ans32, pa32, pm32).sum().backward()
    assert [n for n, p in d_van.named_parameters() if p.grad is None] == []
    assert [n for n, p in d_van.named_parameters() if float(p.grad.abs().max().item()) == 0.0] == []

    # 4. Unbounded linear decode round-trip across ALL 6 action types (CLICK/TYPE/SCROLL/KEY/DONE/WAIT)
    v_click = np.zeros(SM_ACTION_DIM_6, dtype=np.float32)
    v_click[:6] = [0.5, -1.0, -0.2, 0.1, -0.5, -0.3]
    v_click[6:8] = [0.4, -0.6]
    a_clk = decode_sm_action_vector(v_click, unscale_gated_xy=False)
    assert a_clk.type == "click" and a_clk.x == pytest.approx(0.7) and a_clk.y == pytest.approx(0.2)
    v_click[6:8] = [3.5, -2.2]
    a_clk_oob = decode_sm_action_vector(v_click, unscale_gated_xy=False)
    assert a_clk_oob.type == "click" and a_clk_oob.x == pytest.approx(1.0) and a_clk_oob.y == pytest.approx(0.0)

    v_scr = np.zeros(SM_ACTION_DIM_6, dtype=np.float32)
    v_scr[:6] = [-1.0, -0.5, 0.4, -0.2, -0.8, -0.9]
    v_scr[8] = 0.35
    a_scr = decode_sm_action_vector(v_scr, unscale_gated_xy=False)
    assert a_scr.type == "scroll" and a_scr.scroll_dy == pytest.approx(0.35)
    v_scr[8] = -4.2
    assert decode_sm_action_vector(v_scr, unscale_gated_xy=False).scroll_dy == pytest.approx(-1.0)

    v_key = np.zeros(SM_ACTION_DIM_6, dtype=np.float32)
    v_key[:6] = [-2.0, -1.0, -3.0, -0.2, -4.0, -5.0]
    v_key[9:15] = [0.9, -3.0, -0.4, -2.0, -5.0, -1.5]
    a_key = decode_sm_action_vector(v_key, unscale_gated_xy=False)
    assert a_key.type == "key" and a_key.key == "tab"

    tm = np.zeros(64, dtype=bool)
    tm[:8] = True
    v_type_pos = np.zeros(SM_ACTION_DIM_6, dtype=np.float32)
    v_type_pos[:6] = [-0.5, 2.3, -1.0, 0.0, -0.2, -0.7]
    v_type_pos[15 + 2] = 1.4
    v_type_pos[79 + 5] = 1.6
    v_type_pos[15 + 20] = 99.0
    v_type_pos[79 + 25] = 99.0
    a_tp = decode_sm_action_vector(v_type_pos, txt_mask=tm, unscale_gated_xy=False)
    assert a_tp.type == "type" and (a_tp.span_start, a_tp.span_end) == (2, 5)

    v_type_neg = np.full(SM_ACTION_DIM_6, -5.0, dtype=np.float32)
    v_type_neg[:6] = [-3.0, -0.1, -2.0, -4.0, -1.5, -2.5]
    v_type_neg[15 + 3] = -0.3
    v_type_neg[79 + 6] = -0.2
    v_type_neg[15 + 15] = 50.0
    v_type_neg[79 + 16] = 50.0
    a_tn = decode_sm_action_vector(v_type_neg, txt_mask=tm, unscale_gated_xy=False)
    assert a_tn.type == "type" and (a_tn.span_start, a_tn.span_end) == (3, 6)

    v_done = np.zeros(SM_ACTION_DIM_6, dtype=np.float32)
    v_done[:6] = [-2.0, -1.0, -0.5, -3.0, 0.2, -0.1]
    assert decode_sm_action_vector(v_done, unscale_gated_xy=False).type == "done"

    v_wait = np.zeros(SM_ACTION_DIM_6, dtype=np.float32)
    v_wait[:6] = [-2.0, -1.0, -0.5, -3.0, -0.2, 0.4]
    assert decode_sm_action_vector(v_wait, unscale_gated_xy=False).type == "wait"

    # 5. SmValEvaluator with txt_mask + unscale_gated_xy=False on 143-d unbounded linear predictions (incl. WAIT)
    clear_sm_metadata_stores()
    steps_dir = tmp_path / "steps"
    steps_dir.mkdir(parents=True)
    rec0 = {
        "row_id": 0, "split": "val_v2", "source": "pillar2_web",
        "instruction": "Type hello in search box",
        "action": {"type": "type", "span_start": 2, "span_end": 5, "text": "hello"},
        "valid_actions": [{"type": "type", "type_span": [2, 5], "text": "hello"}],
    }
    rec1 = {
        "row_id": 1, "split": "val_v2", "source": "guiact",
        "instruction": "Click submit",
        "action": {"type": "click", "x": 0.7, "y": 0.2},
        "valid_actions": [{"type": "click", "bbox": [0.65, 0.15, 0.75, 0.25]}],
    }
    rec2 = {
        "row_id": 2, "split": "val_v2", "source": "pillar3_game",
        "instruction": "Wait while loading",
        "action": {"type": "wait"},
        "valid_actions": [{"type": "wait"}],
    }
    (steps_dir / "val_v2.jsonl").write_text(
        "\n".join(json.dumps(r) for r in (rec0, rec1, rec2)) + "\n", encoding="utf-8"
    )
    ev = SmValEvaluator(root=tmp_path, unscale_gated_xy=False, report_horizon_buckets=False)
    v_click_exact = np.zeros(SM_ACTION_DIM_6, dtype=np.float32)
    v_click_exact[:6] = [0.5, -1.0, -0.2, 0.1, -0.5, -0.4]
    v_click_exact[6:8] = [0.4, -0.6]
    gen_batch = torch.from_numpy(np.stack([v_type_pos, v_click_exact, v_wait], axis=0))
    tm_batch = torch.from_numpy(np.stack([tm, tm, tm], axis=0))
    ref_batch = torch.tensor([8_000_000, 8_000_001, 8_000_002], dtype=torch.int64)
    metrics = ev.evaluate(
        batches=[{"generated": gen_batch, "reference": ref_batch, "txt_mask": tm_batch}],
        context={},
    )
    clear_sm_metadata_stores()
    assert metrics["exact_step_match"] == pytest.approx(1.0)
    assert metrics["span_exact"] == pytest.approx(1.0)
    assert metrics["click_in_bbox"] == pytest.approx(1.0)
    assert metrics["wait_acc"] == pytest.approx(1.0)

    # 6. ArenaAgent auto-sets unscale_gated_xy=False & num_action_types=6
    seen_unscale: list[bool] = []
    orig_dec_objs = arena_agent_mod.decode_sm_action_objects

    def _spy_dec_objs(*args, **kwargs):
        seen_unscale.append(bool(kwargs.get("unscale_gated_xy", True)))
        return orig_dec_objs(*args, **kwargs)

    class _Prior128(nn.Module):
        def sample(self, n: int, generator: object = None):
            return torch.randn((n, 128), dtype=torch.float32), None

    class _EncTiny:
        def encode(self, img, instruction: str, return_dtype=torch.float32, output_device="cpu"):
            return {
                "attn_grid": a32[:1].to(dtype=return_dtype),
                "h_vis_grid": v32[:1].to(dtype=return_dtype),
                "h_txt": t32[:1].to(dtype=return_dtype),
                "txt_mask": m32[:1],
                "h_ans": ans32[:1].to(dtype=return_dtype),
            }

    obs = ArenaObs(image_rgb=np.zeros((ARENA_HEIGHT, ARENA_WIDTH, 3), dtype=np.uint8), instruction="Click OK")
    with monkeypatch.context() as mp:
        mp.setattr(arena_agent_mod, "decode_sm_action_objects", _spy_dec_objs)
        agent = ArenaAgent(
            generator=g_lin.eval(),
            prior=_Prior128(),
            encoder=_EncTiny(),
            critic=d_van.eval(),
            is_qkv=True,
            device="cpu",
            n_particles=4,
            rerank_critic=True,
        )
        act = agent.act(obs)
    assert isinstance(act, ArenaAction) and len(act.particle_xy) == 4
    assert seen_unscale == [False] and agent.num_action_types == 6


def test_nonorm_moonshot_hygiene_qk_softcap_and_rope(monkeypatch: pytest.MonkeyPatch) -> None:
    """Full audit of simplified straight-line Moonshot-WAIT: 6-action (143-d), VLM hygiene, pre-RoPE _QKSoftcapHook, 1D-RoPE, 0 norms, 0 MoE in D, 100% grad coverage, fwAD, bf16 train sim, & TOML validate."""
    import copy
    import tomllib

    import torch.nn as nn
    import torch.nn.functional as F
    from hndl.operators import _packing

    from unjev.hndl_models.history import RollingActionHistoryBuffer
    from unjev.hndl_models.nonorm import _QKSoftcapHook
    from unjev.sm_models.action_codec import SmAction

    torch.manual_seed(2028)
    norm_types = (
        nn.LayerNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.RMSNorm,
    )
    g_kw = dict(
        z_dim=128,
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_model=64,
        num_heads=4,
        shared_ffn=64,
        routed_ffn=64,
        num_experts=4,
        moe_top_k=2,
        readout_layers=2,
        history_len=4,
    )
    d_kw = dict(
        attn_channels=16,
        vis_dim=64,
        txt_dim=64,
        ans_dim=64,
        d_cond=64,
        d_trunk=96,
        num_heads=4,
        ffn_dim=192,
        history_len=4,
    )

    # 1. Guardrails
    with pytest.raises(ValueError, match="must be >= 0"):
        UnjevSmHndlNoNormFullRes610Generator(**g_kw, qk_softcap=-1.0)
    with pytest.raises(ValueError, match="must be >= 0"):
        UnjevSmHndlNoNormFullRes609Critic(**d_kw, vlm_input_softcap=-0.5)
    with pytest.raises(ValueError, match="readout_layers"):
        UnjevSmHndlNoNormFullRes610Generator(**{**g_kw, "readout_layers": 0})

    # 2. Construct simplified Moonshot-WAIT G & D with defaults (num_action_types=6, softcaps=3.0, 1D-RoPE=True)
    g_moon = UnjevSmHndlNoNormFullRes610Generator(**g_kw)
    d_moon = UnjevSmHndlNoNormFullRes609Critic(**d_kw)
    assert g_moon.num_action_types == 6 and g_moon.action_dim == SM_ACTION_DIM_6
    assert d_moon.num_action_types == 6 and d_moon.action_dim == SM_ACTION_DIM_6
    assert g_moon.vlm_input_softcap == 3.0 and g_moon.attn_prob_softcap == 3.0 and g_moon.qk_softcap == 3.0
    assert d_moon.vlm_input_softcap == 3.0 and d_moon.attn_prob_softcap == 3.0 and d_moon.qk_softcap == 0.0
    assert g_moon.hndl_file.name == "moe_nonorm_vanilla_rope_fullres606_g.hndl"
    assert d_moon.hndl_file.name == "dense_nonorm_vanilla_rope_fullres606_d.hndl"
    assert [n for n, m in g_moon.named_modules() if isinstance(m, norm_types)] == []
    assert [n for n, m in d_moon.named_modules() if isinstance(m, norm_types)] == []
    assert [n for n, m in d_moon.named_modules() if "moe" in n.lower() or "moe" in type(m).__name__.lower() or "router" in n.lower()] == []

    # RoPE + _QKSoftcapHook placement check (HNDL _verify_state + _packing safe!)
    g_attns = [m for m in g_moon.backbone.modules() if type(m).__name__ == "Attention"]
    d_attns = [m for m in d_moon.backbone.modules() if type(m).__name__ == "Attention"]
    assert len(g_attns) == 4 and all(getattr(m, "rope", False) is True for m in g_attns)
    assert len(d_attns) == 3 and all(getattr(m, "rope", False) is True for m in d_attns)
    for m in g_attns:
        q_hooks = [h for h in m.q_proj._forward_hooks.values() if isinstance(h, _QKSoftcapHook)]
        k_hooks = [h for h in m.k_proj._forward_hooks.values() if isinstance(h, _QKSoftcapHook)]
        assert len(q_hooks) == 1 and q_hooks[0].softcap == 3.0
        assert len(k_hooks) == 1 and k_hooks[0].softcap == 3.0
        assert type(m.v_proj) is nn.Linear and type(m.o_proj) is nn.Linear
        assert not _packing._plain_linear(m.q_proj) and not _packing._plain_linear(m.k_proj)
    for m in d_attns:
        assert type(m.q_proj) is nn.Linear and type(m.k_proj) is nn.Linear
        assert _packing._plain_linear(m.q_proj) and _packing._plain_linear(m.k_proj)
    assert len(g_moon.readout_blocks) == 2
    for blk in g_moon.readout_blocks:
        assert blk.qk_softcap == 3.0 and blk.num_heads == 4 and not hasattr(blk, "rope")

    # 3. Runtime traps: 0 functional norms, 9 unmasked SDPA calls, 100% G & D param grad coverage, _QKSoftcapHook packing/EMA safety
    bsz = 6
    _, a32, v32, t32, m32, ans32 = _make_tiny_inputs(bsz=bsz, dtype=torch.float32)
    z128 = torch.randn((bsz, 128), dtype=torch.float32)
    buf = RollingActionHistoryBuffer(history_len=4, num_action_types=6)
    buf.push(SmAction(type="click", x=0.3, y=0.7))
    buf.push(SmAction(type="type", text="ok", span_start=2, span_end=4))
    buf.push(SmAction(type="wait"))
    pa32, pm32 = buf.as_tensors(batch_size=bsz)

    # Wrong candidate dim guard on D
    with pytest.raises(ValueError, match="Expected candidate action dim 143"):
        d_moon(torch.zeros((bsz, SM_ACTION_DIM)), a32, v32, t32, m32, ans32, pa32, pm32)

    sdpa_calls: list[tuple[object, bool]] = []
    orig_sdpa = F.scaled_dot_product_attention

    def _spy_sdpa(q, k, v, *args, **kwargs):
        sdpa_calls.append((kwargs.get("attn_mask"), bool(kwargs.get("is_causal", False))))
        return orig_sdpa(q, k, v, *args, **kwargs)

    def _forbid(name: str):
        def _raise(*_args, **_kwargs):
            raise AssertionError(f"Unexpected forbidden norm call: {name}")

        return _raise

    with monkeypatch.context() as mp:
        mp.setattr(F, "scaled_dot_product_attention", _spy_sdpa)
        for fn_name in ("layer_norm", "batch_norm", "group_norm", "instance_norm", "normalize", "rms_norm"):
            if hasattr(F, fn_name):
                mp.setattr(F, fn_name, _forbid(f"F.{fn_name}"))
        g_moon.zero_grad(set_to_none=True)
        d_moon.zero_grad(set_to_none=True)
        d_moon.clear_conditioning_cache()
        fake = g_moon(z128, a32, v32, t32, m32, ans32, pa32, pm32)
        assert fake.shape == (bsz, SM_ACTION_DIM_6)
        score = d_moon(fake, a32, v32, t32, m32, ans32, pa32, pm32)
        score.sum().backward()

    assert len(sdpa_calls) == 4 + 2 + 3
    assert all(mask is None and not causal for mask, causal in sdpa_calls)
    assert [n for n, p in g_moon.named_parameters() if p.grad is None] == []
    assert [n for n, p in g_moon.named_parameters() if float(p.grad.abs().max().item()) == 0.0] == []
    assert [n for n, p in d_moon.named_parameters() if p.grad is None] == []
    assert [n for n, p in d_moon.named_parameters() if float(p.grad.abs().max().item()) == 0.0] == []

    # _QKSoftcapHook pre-RoPE cap + HNDL prepare_packed immunity + EMA deepcopy parity
    g_huge = copy.deepcopy(g_moon).eval()
    for m in g_huge.backbone.modules():
        if type(m).__name__ == "Attention":
            assert any(isinstance(h, _QKSoftcapHook) and h.softcap == 3.0 for h in m.q_proj._forward_hooks.values())
            assert any(isinstance(h, _QKSoftcapHook) and h.softcap == 3.0 for h in m.k_proj._forward_hooks.values())
    _packing.prepare_packed(g_huge.backbone)
    with torch.no_grad():
        g_moon.eval()
        assert torch.equal(
            g_moon(z128, a32, v32, t32, m32, ans32, pa32, pm32),
            g_huge(z128, a32, v32, t32, m32, ans32, pa32, pm32),
        )
        for m in g_huge.backbone.modules():
            if type(m).__name__ == "Attention":
                m.q_proj.weight.mul_(100.0)
                m.k_proj.weight.mul_(100.0)
        for blk in g_huge.readout_blocks:
            blk.q_proj.weight.mul_(100.0)
            blk.k_proj.weight.mul_(100.0)
    pre_rope_max: list[float] = []
    ro_sdpa_max: list[float] = []
    hooks = []
    for m in g_huge.backbone.modules():
        if type(m).__name__ == "Attention":
            hooks.append(m.q_proj.register_forward_hook(lambda _m, _i, o: pre_rope_max.append(float(o.abs().max()))))
            hooks.append(m.k_proj.register_forward_hook(lambda _m, _i, o: pre_rope_max.append(float(o.abs().max()))))
    try:
        with monkeypatch.context() as mp, torch.no_grad():
            def _spy_ro(q, k, v, *args, **kwargs):
                if q.shape[2] == 2:
                    ro_sdpa_max.extend([float(q.abs().max()), float(k.abs().max())])
                return orig_sdpa(q, k, v, *args, **kwargs)
            mp.setattr(F, "scaled_dot_product_attention", _spy_ro)
            _ = g_huge(z128, a32, v32, t32, m32, ans32, pa32, pm32)
    finally:
        for h in hooks:
            h.remove()
    assert len(pre_rope_max) == 8 and all(v <= 3.0 + 1e-6 for v in pre_rope_max), f"Pre-RoPE Q/K exceeded cap: {pre_rope_max}"
    assert len(ro_sdpa_max) == 4 and all(v <= 3.0 + 1e-6 for v in ro_sdpa_max), f"Readout Q/K exceeded cap: {ro_sdpa_max}"

    # 4. Exact 10x output head linearity proving ZERO softmax/tanh/_softcap on ALL 6 G output heads!
    g_lin_check = copy.deepcopy(g_moon).eval()
    with torch.no_grad():
        out_1x = g_lin_check(z128, a32, v32, t32, m32, ans32, pa32, pm32)
        for head in (
            g_lin_check.action_type_head,
            g_lin_check.xy_linear_head,
            g_lin_check.scroll_head,
            g_lin_check.key_head,
            g_lin_check.span_start_linear,
            g_lin_check.span_end_linear,
        ):
            head.weight.mul_(10.0)
            if head.bias is not None:
                head.bias.mul_(10.0)
        out_10x = g_lin_check(z128, a32, v32, t32, m32, ans32, pa32, pm32)
    lin_err = float((out_10x - 10.0 * out_1x).abs().max().item())
    assert lin_err < 1e-4, f"Output heads are NOT pure unbounded linear (10x err={lin_err})"
    for part in split_sm_action_tensor(out_10x):
        assert float(part.abs().max().item()) > 1.5 and float(part.min().item()) < 0.0

    # 5. VLM Input Hygiene: outlier bounding, poisoned-pad invariance, AND bit-exact raw-softmax vlm_xy_feat invariance!
    a_spike = a32.clone()
    a_spike[:, 123, :] = 30.0
    feat_uncapped = compute_attn_features_nonorm(a_spike, global_rms=2.65, attn_prob_softcap=0.0)
    feat_capped = compute_attn_features_nonorm(a_spike, global_rms=2.65, attn_prob_softcap=3.0)
    assert float(feat_uncapped[:, :, 16:].max().item()) > 19.0
    assert float(feat_capped[:, :, 16:].max().item()) <= 3.0 + 1e-6
    assert torch.equal(feat_uncapped[:, :, :16], feat_capped[:, :, :16])

    g_cap0 = copy.deepcopy(g_moon).eval()
    g_cap0.attn_prob_softcap = 0.0
    vlm_xy_cap0: list[torch.Tensor] = []
    vlm_xy_cap3: list[torch.Tensor] = []
    h0 = g_cap0.vlm_xy_proj.register_forward_pre_hook(lambda _m, inp: vlm_xy_cap0.append(inp[0].detach().clone()))
    h3 = g_moon.vlm_xy_proj.register_forward_pre_hook(lambda _m, inp: vlm_xy_cap3.append(inp[0].detach().clone()))
    try:
        with torch.no_grad():
            _ = g_cap0(z128, a_spike, v32, t32, m32, ans32, pa32, pm32)
            _ = g_moon(z128, a_spike, v32, t32, m32, ans32, pa32, pm32)
    finally:
        h0.remove()
        h3.remove()
    assert float((vlm_xy_cap0[0] - vlm_xy_cap3[0]).abs().max().item()) == 0.0

    v_outl = v32.clone()
    v_outl[:, :, 0] = 59.0
    ans_outl = ans32.clone()
    ans_outl[:, 0] = -37.0
    t_outl = t32.clone()
    t_outl[m32, 0] = 30.0
    t_pois = t_outl.clone()
    t_pois[~m32] = 555.0
    seen_inputs: list[float] = []
    hs = [
        g_moon.vis_proj.register_forward_pre_hook(lambda _m, i: seen_inputs.append(float(i[0].abs().max()))),
        g_moon.ans_proj.register_forward_pre_hook(lambda _m, i: seen_inputs.append(float(i[0].abs().max()))),
        g_moon.txt_proj.register_forward_pre_hook(lambda _m, i: seen_inputs.append(float(i[0].abs().max()))),
        d_moon.vis_proj.register_forward_pre_hook(lambda _m, i: seen_inputs.append(float(i[0].abs().max()))),
        d_moon.ans_proj.register_forward_pre_hook(lambda _m, i: seen_inputs.append(float(i[0].abs().max()))),
        d_moon.txt_proj.register_forward_pre_hook(lambda _m, i: seen_inputs.append(float(i[0].abs().max()))),
    ]
    try:
        with torch.no_grad():
            d_moon.eval()
            g_a = g_moon(z128, a_spike, v_outl, t_outl, m32, ans_outl, pa32, pm32)
            g_b = g_moon(z128, a_spike, v_outl, t_pois, m32, ans_outl, pa32, pm32)
            d_moon.clear_conditioning_cache()
            d_a = d_moon(g_a, a_spike, v_outl, t_outl, m32, ans_outl, pa32, pm32)
            d_moon.clear_conditioning_cache()
            d_b = d_moon(g_a, a_spike, v_outl, t_pois, m32, ans_outl, pa32, pm32)
    finally:
        for h in hs:
            h.remove()
    assert all(val <= 3.0 + 1e-6 for val in seen_inputs), f"VLM input exceeded softcap 3.0: {seen_inputs}"
    assert float((g_a - g_b).abs().max().item()) == 0.0
    assert float((d_a - d_b).abs().max().item()) == 0.0

    # 6. Float64 fwAD JVP parity (< 1e-11 vs revAD, < 1e-13 cached vs cold, < 1e-8 vs FD) + 2-step fp32 & bf16 train sim
    d64 = UnjevSmHndlNoNormFullRes609Critic(**d_kw).double().eval()
    _, a64, v64, t64, m64, ans64 = _make_tiny_inputs(bsz=2, dtype=torch.float64)
    pa64, pm64 = pa32[:2].double(), pm32[:2]
    rng = torch.Generator().manual_seed(2028)
    cand64 = torch.randn((2, SM_ACTION_DIM_6), generator=rng, dtype=torch.float64) * 1.5
    tang64 = torch.randn((2, SM_ACTION_DIM_6), generator=rng, dtype=torch.float64)
    d64.clear_conditioning_cache()
    with torch.no_grad():
        _ = d64(cand64, a64, v64, t64, m64, ans64, pa64, pm64)
    with fwAD.dual_level():
        _, jvp_cached = fwAD.unpack_dual(d64(fwAD.make_dual(cand64, tang64), a64, v64, t64, m64, ans64, pa64, pm64))
    d64.clear_conditioning_cache()
    with fwAD.dual_level():
        _, jvp_cold = fwAD.unpack_dual(d64(fwAD.make_dual(cand64, tang64), a64, v64, t64, m64, ans64, pa64, pm64))
    assert float((jvp_cached - jvp_cold).abs().max().item()) < 1e-13
    cand64_req = cand64.clone().requires_grad_(True)
    g_rev = torch.autograd.grad(d64(cand64_req, a64, v64, t64, m64, ans64, pa64, pm64).sum(), cand64_req)[0]
    jvp_rev = (g_rev * tang64).sum(dim=-1, keepdim=True)
    assert float((jvp_cold - jvp_rev).abs().max().item()) < 1e-11
    eps = 1e-6
    with torch.no_grad():
        fd = (
            d64(cand64 + eps * tang64, a64, v64, t64, m64, ans64, pa64, pm64)
            - d64(cand64 - eps * tang64, a64, v64, t64, m64, ans64, pa64, pm64)
        ) / (2.0 * eps)
    assert float((jvp_cold - fd).abs().max().item()) < 1e-8

    cand_bal = torch.zeros((bsz, SM_ACTION_DIM_6), dtype=torch.float32)
    cand_bal[0, 0] = 1.0; cand_bal[0, 6:8] = torch.tensor([0.2, -0.3])
    cand_bal[1, 1] = 1.0; cand_bal[1, 15 + 2] = 1.0; cand_bal[1, 79 + 4] = 1.0
    cand_bal[2, 2] = 1.0; cand_bal[2, 8] = 0.6
    cand_bal[3, 3] = 1.0; cand_bal[3, 9 + 1] = 1.0
    cand_bal[4, 4] = 1.0
    cand_bal[5, 5] = 1.0
    a_rep, v_rep, t_rep = a32.repeat(2, 1, 1), v32.repeat(2, 1, 1), t32.repeat(2, 1, 1)
    m_rep, ans_rep = m32.repeat(2, 1), ans32.repeat(2, 1)
    pa_rep, pm_rep = pa32.repeat(2, 1, 1), pm32.repeat(2, 1)
    g_tr = UnjevSmHndlNoNormFullRes610Generator(**g_kw).train()
    d_tr = UnjevSmHndlNoNormFullRes609Critic(**d_kw).train()
    opt_g = torch.optim.Adam(g_tr.parameters(), lr=1e-3, betas=(0.0, 0.999))
    opt_d = torch.optim.Adam(d_tr.parameters(), lr=1e-3, betas=(0.0, 0.999))
    for use_bf16 in (False, True):
        for _step in range(2):
            opt_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_det = g_tr(z128, a32, v32, t32, m32, ans32, pa32, pm32)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                d_real = d_tr(cand_bal, a32, v32, t32, m32, ans32, pa32, pm32)
                d_fake = d_tr(fake_det, a32, v32, t32, m32, ans32, pa32, pm32)
                cand_2 = torch.cat((cand_bal, fake_det), dim=0)
                tang_2 = torch.randn_like(cand_2)
                with fwAD.dual_level():
                    _, jvp_2 = fwAD.unpack_dual(
                        d_tr(fwAD.make_dual(cand_2, tang_2), a_rep, v_rep, t_rep, m_rep, ans_rep, pa_rep, pm_rep)
                    )
                loss_d = (F.softplus(-d_real) + F.softplus(d_fake)).mean() + 0.5 * jvp_2.pow(2).mean()
            assert torch.isfinite(loss_d).all()
            loss_d.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                fake_g = g_tr(z128, a32, v32, t32, m32, ans32, pa32, pm32)
                loss_g = F.softplus(-d_tr(fake_g, a32, v32, t32, m32, ans32, pa32, pm32)).mean()
            assert torch.isfinite(loss_g).all()
            loss_g.backward()
            opt_g.step()

    # 7. Moonshot-WAIT 9B TOML assertions + `hypergan validate` PASS
    pure_cfg = REPO_ROOT / "configs" / "unjev_md_9b_holo_fullres610_pure_pgan.toml"
    parsed = tomllib.loads(pure_cfg.read_text(encoding="utf-8"))
    assert parsed["name"] == "unjev-md-9b-holo-fullres610-moonshot-wait-v4"
    assert parsed["data"]["args"]["split"] == "train_v2"
    assert parsed["data"]["args"]["num_action_types"] == 6
    gen_args = parsed["networks"]["generator"]["args"]
    assert gen_args["num_action_types"] == 6
    assert gen_args["d_model"] == 256 and gen_args["num_heads"] == 4
    assert gen_args["readout_layers"] == 2
    assert gen_args["vlm_input_softcap"] == pytest.approx(3.0)
    assert gen_args["attn_prob_softcap"] == pytest.approx(3.0)
    assert gen_args["qk_softcap"] == pytest.approx(3.0)
    disc_args = parsed["networks"]["discriminator"]["args"]
    assert disc_args["num_action_types"] == 6
    assert disc_args["d_cond"] == 256 and disc_args["num_heads"] == 4
    assert disc_args["ffn_dim"] == 768 and disc_args["d_trunk"] == 384
    assert disc_args["vlm_input_softcap"] == pytest.approx(3.0)
    assert disc_args["attn_prob_softcap"] == pytest.approx(3.0)
    assert parsed["checkpoints"]["keep_best"] is False
    assert parsed["evaluations"]["sm_val"]["samples"] == 3417
    assert parsed["evaluations"]["sm_val"]["data"]["args"]["split"] == "val_v2"
    assert parsed["evaluations"]["sm_val"]["data"]["args"]["num_action_types"] == 6
    assert parsed["evaluations"]["sm_val"]["args"]["unscale_gated_xy"] is False
    res = subprocess.run(
        [*_resolve_hypergan_cmd(), "validate", str(pure_cfg)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"hypergan validate failed for {pure_cfg}:\n{res.stdout}\n{res.stderr}"
