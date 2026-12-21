"""Unit and HyperGAN end-to-end integration tests for unjev ParticleGAN models & bridge."""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import pytest
import torch
import torch.autograd.forward_ad as fwAD
from safetensors.torch import save_file

from particlegan import bind_formulation_records, critic_g_step_mode, get_recipe, init
from particlegan.optim.constraint_geometry import constraint_geometry_backward

import hypergan as hg
from hypergan.particlegan_runtime import DualSafeSoftmaxMode, invoke_critic_penalty

from unjev.data.generator import DatasetBuildConfig, build_dataset
from unjev.env.schema import ACTION_DIM_CHAR, ACTION_DIM_VOCAB, Action
from unjev.hypergan_bridge import (
    ActionOverlayPreview,
    MineOSHyperGANData,
    MineOSValEvaluator,
    ParticleCloudLatents,
    ParticleCloudPreview,
    clear_metadata_stores,
)
from unjev.models import (
    UnjevCritic,
    UnjevGenerator,
    action_dim_for_head,
    compose_action_tensor,
    decode_action_batch,
    decode_action_tensor,
    encode_action_tensor,
    encode_actions_batch,
    format_action_str,
    split_action_tensor,
)
from unjev.vlm.cache_lookup import (
    CACHE_FILE_PREFIX,
    JevFeatureLookup,
    clear_cache_stores,
    decode_row_id,
    encode_row_id,
    sha256_file,
)


@pytest.mark.parametrize("text_head", ["char", "vocab"])
def test_action_codec_roundtrip_and_gating(text_head: str) -> None:
    actions = [
        Action(type="click", x=0.125, y=0.875),
        Action(type="type", text="alpha"),
        Action(type="type", text="4242"),
        Action(type="done"),
    ]
    batch = encode_actions_batch(actions, text_head=text_head)
    assert batch.shape == (len(actions), action_dim_for_head(text_head))
    decoded = decode_action_batch(batch, text_head=text_head)
    for orig, dec in zip(actions, decoded):
        assert dec["type"] == orig.type
        if orig.type == "click":
            assert abs(dec["x"] - orig.x) < 1e-5
            assert abs(dec["y"] - orig.y) < 1e-5
        elif orig.type == "type":
            assert dec["text"] == orig.text
        assert format_action_str(dec) == orig.canonical_str()

    # Check unused-head gating on compose_action_tensor
    type_logits = torch.tensor([[20.0, -20.0, -20.0], [-20.0, 20.0, -20.0], [-20.0, -20.0, 20.0]])
    xy_raw = torch.tensor([[0.5, -0.5], [0.9, 0.9], [-0.9, -0.9]])
    if text_head == "char":
        text_logits = torch.randn(3, 8, 37)
    else:
        text_logits = torch.randn(3, 65)
    composed = compose_action_tensor(type_logits, xy_raw, text_logits, text_head=text_head, gate_unused=True)
    p_type, xy, text_probs = split_action_tensor(composed, text_head=text_head)
    assert torch.allclose(xy[0], xy_raw[0], atol=1e-4)
    assert torch.allclose(xy[1], torch.zeros(2), atol=1e-4)
    assert torch.allclose(xy[2], torch.zeros(2), atol=1e-4)
    if text_head == "char":
        # Non-type rows collapse strictly to <PAD> (index 0)
        assert float(text_probs[0, :, 0].min().item()) > 0.9999
        assert float(text_probs[2, :, 0].min().item()) > 0.9999
    else:
        assert float(text_probs[0, 0].item()) > 0.9999
        assert float(text_probs[2, 0].item()) > 0.9999


@pytest.mark.parametrize("text_head", ["char", "vocab"])
def test_generator_critic_strict_init_and_fwad(text_head: str) -> None:
    torch.manual_seed(0)
    G = UnjevGenerator(z_dim=16, vlm_dim=64, d_model=32, num_heads=4, grid_size=6, max_txt_len=12, text_head=text_head)
    D = UnjevCritic(vlm_dim=64, d_cond=32, d_trunk=64, d_text=32, num_heads=4, grid_size=6, max_txt_len=12, text_head=text_head)

    # Strict deterministic orthogonal init must cover 100% of parameters
    init.deterministic_orthogonal_(G, seed=0, strict=True)
    init.deterministic_orthogonal_(D, seed=1, strict=True)

    bsz = 4
    z = torch.randn(bsz, 16)
    h_ans = torch.randn(bsz, 64)
    h_vis = torch.randn(bsz, 36, 64)
    h_txt = torch.randn(bsz, 12, 64)
    tmask = torch.ones(bsz, 12, dtype=torch.bool)
    tmask[:, 8:] = False

    a_fake = G(z, h_ans, h_vis, h_txt, tmask)
    assert a_fake.shape == (bsz, action_dim_for_head(text_head))
    assert torch.isfinite(a_fake).all()

    # Multi-particle [B, K, Z] forward
    z_cloud = torch.randn(bsz, 8, 16)
    a_cloud = G(z_cloud, h_ans, h_vis, h_txt, tmask)
    assert a_cloud.shape == (bsz, 8, action_dim_for_head(text_head))
    assert torch.isfinite(a_cloud).all()

    # Exact fwAD JVP + reverse-mode backward through UnjevCritic under DualSafeSoftmaxMode
    cand = a_fake.detach().clone().requires_grad_(True)
    tangent = torch.randn_like(cand)
    with fwAD.dual_level(), DualSafeSoftmaxMode():
        dual_cand = fwAD.make_dual(cand, tangent)
        out = D(dual_cand, h_ans, h_vis, h_txt, tmask)
        primal, jvp = fwAD.unpack_dual(out)
        assert primal.shape == (bsz, 1) and jvp is not None and jvp.shape == (bsz, 1)
        assert torch.isfinite(primal).all() and torch.isfinite(jvp).all()
        (jvp.square().mean()).backward()
    assert cand.grad is not None and torch.isfinite(cand.grad).all()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in D.parameters())

    # Verify non-zero critic gradient flow to text slots on TYPE actions and spatial xy on CLICK actions
    type_act = encode_actions_batch([Action("type", text="frost")] * bsz, text_head=text_head).requires_grad_(True)
    d_out = D(type_act, h_ans, h_vis, h_txt, tmask).sum()
    g_act = torch.autograd.grad(d_out, type_act)[0]
    assert float(g_act[:, 5:].abs().sum().item()) > 0.0
    click_act = encode_actions_batch([Action("click", 0.35, 0.65)] * bsz, text_head=text_head).requires_grad_(True)
    d_click = D(click_act, h_ans, h_vis, h_txt, tmask).sum()
    g_click = torch.autograd.grad(d_click, click_act)[0]
    assert float(g_click[:, 3:5].abs().sum().item()) > 0.0


def test_unified_v20_standalone_step_cpu() -> None:
    torch.manual_seed(7)
    bsz, z_dim = 8, 16
    G = UnjevGenerator(z_dim=z_dim, vlm_dim=64, d_model=32, num_heads=4, grid_size=4, max_txt_len=8, text_head="char")
    D = UnjevCritic(vlm_dim=64, d_cond=32, d_trunk=64, d_text=32, num_heads=4, grid_size=4, max_txt_len=8, text_head="char")
    recipe = get_recipe("unified_v20", z_dim=z_dim, num_particles=64, batch_size=bsz, total_steps=10)
    prior = recipe.make_prior()
    init.deterministic_orthogonal_(G, seed=0, strict=True)
    init.deterministic_orthogonal_(D, seed=1, strict=True)
    init.deterministic_orthogonal_(prior)
    gan = recipe.make_loss()
    opt_g, opt_d = recipe.make_optimizers(G, D, prior)
    G._unified_v20_allow_multi_input = True
    spread = recipe.make_prior_regularizer(prior=prior)
    penalty = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, gan, spread, generator=G)

    h_ans = torch.randn(bsz, 64)
    h_vis = torch.randn(bsz, 16, 64)
    h_txt = torch.randn(bsz, 8, 64)
    tmask = torch.ones(bsz, 8, dtype=torch.bool)
    a_real = encode_actions_batch(
        [Action("click", 0.25, 0.75), Action("type", text="neo"), Action("done"), Action("click", 0.6, 0.4)] * 2
    )

    for _ in range(3):
        z, pids = prior.sample(bsz)
        a_fake = G(z, h_ans, h_vis, h_txt, tmask)
        opt_d.zero_grad(set_to_none=True)
        d_r = D(a_real, h_ans, h_vis, h_txt, tmask)
        d_f = D(a_fake.detach(), h_ans, h_vis, h_txt, tmask)
        d_loss = gan.d_loss(d_r, d_f) + invoke_critic_penalty(penalty, D, a_real, a_fake.detach(), h_ans, h_vis, h_txt, tmask)
        d_loss.backward()
        opt_d.step()

        with critic_g_step_mode(D):
            opt_g.zero_grad(set_to_none=True)
            g_loss = gan.g_loss(D(a_fake, h_ans, h_vis, h_txt, tmask), D(a_real, h_ans, h_vis, h_txt, tmask).detach())
            tot_g = g_loss + spread(prior.z[pids.unique()])
            if hasattr(opt_g, "set_sampled_rows"):
                opt_g.set_sampled_rows(prior.z, pids)
            constraint_geometry_backward(tot_g, opt_g, (g_loss,))
            opt_g.step()

    assert torch.isfinite(d_loss) and torch.isfinite(g_loss)


def _write_synthetic_jev_caches(root: Path) -> dict[str, int]:
    """Write lightweight synthetic fp16 safetensors caches matching JevFeatureLookup contract."""
    cache_dir = root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    rng = torch.Generator().manual_seed(123)
    for split in ("train", "val", "test_holdout"):
        steps_path = root / "steps" / f"{split}.jsonl"
        n = sum(1 for line in steps_path.open("r", encoding="utf-8") if line.strip())
        counts[split] = n
        tensors = {
            "h_ans": torch.randn((n, 1024), generator=rng, dtype=torch.float32).to(torch.float16),
            "h_vis_grid": torch.randn((n, 144, 1024), generator=rng, dtype=torch.float32).to(torch.float16),
            "h_txt": torch.randn((n, 32, 1024), generator=rng, dtype=torch.float32).to(torch.float16),
            "txt_mask": torch.ones((n, 32), dtype=torch.bool),
        }
        save_file(tensors, str(cache_dir / f"{CACHE_FILE_PREFIX}_{split}.safetensors"))
        meta = {"split": split, "num_rows": n, "steps_sha256": sha256_file(steps_path)}
        (cache_dir / f"{CACHE_FILE_PREFIX}_{split}.json").write_text(json.dumps(meta), encoding="utf-8")
    return counts


def test_hypergan_end_to_end_smoke_train_previews_eval_and_checkpoint(tmp_path: Path) -> None:
    """Full end-to-end HyperGAN smoke train: unified_v20 + 3-col previews + val eval + checkpoint load."""
    clear_metadata_stores()
    clear_cache_stores()
    ds_root = tmp_path / "mineos_smoke"
    build_dataset(
        DatasetBuildConfig(
            root_dir=ds_root,
            train_episodes=16,
            val_episodes=8,
            test_in_dist_episodes=4,
            test_ood_visual_episodes=2,
            test_ood_text_episodes=2,
            image_size=192,
            workers=1,
            generate_previews=False,
        )
    )
    counts = _write_synthetic_jev_caches(ds_root)
    val_count = counts["val"]

    # Verify preview/bridge modules have lightweight deepcopy (<16 KB)
    ov = ActionOverlayPreview(root=ds_root, preview_size=128)
    pc = ParticleCloudPreview(root=ds_root, preview_size=128)
    assert len(pickle.dumps(copy.deepcopy(ov))) < 16_384
    assert len(pickle.dumps(copy.deepcopy(pc))) < 16_384

    # Verify MineOSHyperGANData strict tensor contract & global row_id split encoding
    val_loader = MineOSHyperGANData(
        root=ds_root, split="val", sampling="sequential", include_real_image=False, include_wrong_action=False
    )
    val_batch = val_loader(4, generator=torch.Generator().manual_seed(0))
    assert set(val_batch) == {"real", "action", "row_id"}
    for t in val_batch.values():
        assert isinstance(t, torch.Tensor) and t.shape[0] == 4
    sp, _ = decode_row_id(int(val_batch["row_id"][0].item()))
    assert sp == "val"
    assert isinstance(val_loader.resume_identity(), dict)

    # Write a fast CPU HyperGAN TOML matching configs/unjev_mineos_xs.toml structure
    toml_path = tmp_path / "smoke_unjev.toml"
    run_dir = tmp_path / "run_smoke"
    toml_text = f"""
format = "hypergan-model/1"
name = "unjev-smoke"
defaults = "particlegan:unified_v20"

[data]
factory = "unjev.hypergan_bridge:MineOSHyperGANData"
args = {{ root = "{ds_root}", split = "train", sampling = "random", text_head = "char", preview_size = 128, include_real_image = true, include_wrong_action = true, include_alt_modes = true, render_real_limit = 4 }}

[prior]
kind = "particles"
z_dim = 16
num_particles = 64
initialization_seed = 2

[networks.jev_features]
role = "auxiliary"
trainable = false
inputs = {{ row_id = "batch.row_id" }}
module = "unjev.vlm.cache_lookup:JevFeatureLookup"
args = {{ cache_dir = "{ds_root / 'cache'}", split = "auto", resident_on_cuda = false, resident_on_cpu = false, verify_sha256 = true }}

[networks.generator]
role = "generator"
inputs = {{ z = "latent", h_ans = "jev_features.h_ans", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask" }}
module = "unjev.models:UnjevGenerator"
args = {{ z_dim = 16, vlm_dim = 1024, d_model = 32, num_heads = 4, grid_size = 12, max_txt_len = 32, text_head = "char" }}

[networks.discriminator]
role = "critic"
inputs = {{ candidate = "candidate", h_ans = "jev_features.h_ans", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask" }}
module = "unjev.models:UnjevCritic"
args = {{ vlm_dim = 1024, d_cond = 32, d_trunk = 64, d_text = 32, num_heads = 4, grid_size = 12, max_txt_len = 32, text_head = "char" }}

[networks.preview_pred]
role = "auxiliary"
trainable = false
inputs = {{ action = "generator", row_id = "batch.row_id" }}
module = "unjev.hypergan_bridge:ActionOverlayPreview"
args = {{ root = "{ds_root}", text_head = "char", preview_size = 128 }}

[networks.cloud_latents]
role = "auxiliary"
trainable = false
inputs = {{ latent = "latent" }}
module = "unjev.hypergan_bridge:ParticleCloudLatents"
args = {{ num_particles = 8, seed = 10001 }}

[networks.gen_cloud]
role = "auxiliary"
reuse = "generator"
inputs = {{ z = "cloud_latents", h_ans = "jev_features.h_ans", h_vis_grid = "jev_features.h_vis_grid", h_txt = "jev_features.h_txt", txt_mask = "jev_features.txt_mask" }}

[networks.preview_cloud]
role = "auxiliary"
trainable = false
inputs = {{ action = "generator", cloud_actions = "gen_cloud", row_id = "batch.row_id" }}
module = "unjev.hypergan_bridge:ParticleCloudPreview"
args = {{ root = "{ds_root}", text_head = "char", preview_size = 128 }}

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
steps = 6
batch_size = 4
seed = 0
device = "cpu"
precision = "float32"
initialization = "deterministic_orthogonal"
ema = 0.99
phase_draws = "independent"
data_rng_device = "cpu"
data_seed_offset = 2
prior_seed_offset = 3

[run]
checkpoint_every = 3
preview_every = 3
progress_every = 3

[checkpoints]
keep_last = 2
keep_best = {{ metric = "mineos_val.exact_step_match", mode = "max", count = 1 }}
export_bundle = "on_eval"

[sampling]
count = 3
seed = 10000
output = "preview_pred"
comparison = [
  {{ label = "GT Overlay", binding = "batch.real" }},
  {{ label = "Agent Pred", binding = "preview_pred" }},
  {{ label = "8-Particle Cloud", binding = "preview_cloud" }},
]

[metrics]
preset = "standard"
every_steps = 3

[evaluations.mineos_val]
factory = "unjev.hypergan_bridge:MineOSValEvaluator"
output = "generator"
inputs = {{ generated = "generated", reference = "reference" }}
every = 3
timeout = 120
on_error = "fail"
on_busy = "skip"
device = "cpu"
samples = {min(val_count, 8)}
batch_size = 4
seed = 34002

[evaluations.mineos_val.args]
root = "{ds_root}"
text_head = "char"

[evaluations.mineos_val.data]
factory = "unjev.hypergan_bridge:MineOSHyperGANData"
args = {{ root = "{ds_root}", split = "val", sampling = "sequential", text_head = "char", preview_size = 128, include_real_image = false, include_wrong_action = false, include_alt_modes = false }}
"""
    toml_path.write_text(toml_text.strip() + "\n", encoding="utf-8")

    model = hg.load(toml_path)
    run = hg.train(model, run_dir=run_dir, devices="cpu")
    assert run.path == run_dir

    # Verify checkpoint + EMA extraction + critic extraction via eval_holdout loader
    from scripts.eval_holdout import load_unjev_checkpoint, resolve_checkpoint_path, run_cached_offline_eval
    from unjev.data.loader import MineOSStepDataset

    ckpt_path = resolve_checkpoint_path(run_dir, "latest")
    gen, prior, critic, meta = load_unjev_checkpoint(ckpt_path, torch.device("cpu"))
    assert meta["step"] == 6
    assert meta["text_head"] == "char"
    assert critic is not None

    # Verify 3-column comparison preview PNGs and mineos_val evaluation receipts were published
    comparison_pngs = list((run_dir / "previews").rglob("comparison.png"))
    assert comparison_pngs, f"Expected Observatory comparison.png previews in {run_dir / 'previews'}"
    # Verify comparison.png is actually rendered (non-blank!) under no_grad while fast-path returns zeros under grad
    from PIL import Image
    import numpy as np

    comp_arr = np.asarray(Image.open(comparison_pngs[-1]).convert("RGB"))
    assert float(comp_arr.std()) > 10.0, "Observatory comparison.png appears blank!"
    ov_eval = ActionOverlayPreview(root=ds_root, preview_size=64).eval()
    act_one = val_batch["action"][:2]
    rid_one = val_batch["row_id"][:2]
    with torch.enable_grad():
        z_fast = ov_eval(act_one, rid_one)
        assert float(z_fast.abs().max().item()) == 0.0
    with torch.no_grad():
        img_real = ov_eval(act_one, rid_one)
        assert float(img_real.abs().max().item()) > 0.0

    receipts = list((run_dir / "metrics" / "evaluations").rglob("receipt.json"))
    assert receipts, f"Expected evaluation receipts in {run_dir / 'metrics' / 'evaluations'}"
    parsed_receipts = [json.loads(p.read_text(encoding="utf-8")) for p in receipts]
    val_receipts = [r for r in parsed_receipts if r.get("metric_id") == "mineos_val" and r.get("status") == "complete"]
    assert val_receipts, f"Expected completed mineos_val receipt, got: {parsed_receipts}"
    assert "exact_step_match" in val_receipts[-1]["result"]["values"]

    # Verify fast cached offline eval runs end-to-end on the loaded checkpoint
    step_ds = MineOSStepDataset(ds_root, split="test_holdout", text_head="char", include_alt_modes=False, load_images=False)
    off = run_cached_offline_eval(
        step_ds, gen, prior, critic, ds_root / "cache", text_head="char", device=torch.device("cpu"), n_particles=4, batch_size=4
    )
    assert "offline_k1_and_diversity" in off
    assert "offline_k16_critic_rerank" in off
    assert 0.0 <= off["offline_k1_and_diversity"]["overall"]["action_type_acc"] <= 1.0


def test_mineos_val_evaluator_oracle_and_mine_hit_metrics(tmp_path: Path) -> None:
    """Regression test (#24): minesweeper_exact_match and offline_mine_hit read exact aggregate keys."""
    clear_metadata_stores()
    ds_root = tmp_path / "mineos_eval_check"
    build_dataset(
        DatasetBuildConfig(
            root_dir=ds_root,
            train_episodes=8,
            val_episodes=20,
            test_in_dist_episodes=4,
            test_ood_visual_episodes=2,
            test_ood_text_episodes=2,
            image_size=192,
            workers=1,
            generate_previews=False,
        )
    )
    val_loader = MineOSHyperGANData(
        root=ds_root, split="val", sampling="sequential", include_real_image=False, include_wrong_action=False
    )
    n_val = len(val_loader)
    batch = val_loader(n_val, generator=torch.Generator().manual_seed(0))

    evaluator = MineOSValEvaluator(root=ds_root, text_head="char")

    # 1. Oracle predictions must score 1.0 on exact_step_match AND minesweeper_exact_match, 0.0 on offline_mine_hit
    oracle_metrics = evaluator.evaluate(
        batches=[{"generated": batch["action"], "reference": batch["real"]}],
        context={},
    )
    assert oracle_metrics["exact_step_match"] == pytest.approx(1.0)
    assert oracle_metrics["minesweeper_exact_match"] == pytest.approx(1.0)
    assert oracle_metrics["offline_mine_hit"] == pytest.approx(0.0)

    # 2. Intentional clicks at mine centers must produce non-zero offline_mine_hit
    store = MineOSHyperGANData(root=ds_root, split="val", sampling="sequential", include_real_image=False, include_wrong_action=False)
    from unjev.hypergan_bridge.data import get_step_metadata_store

    meta_store = get_step_metadata_store(ds_root)
    mine_actions = []
    mine_rids = []
    for gid in batch["row_id"].tolist():
        rec = meta_store.get_record_by_global_id(int(gid))
        mboxes = rec.get("mine_bboxes", [])
        if rec["action"]["type"] == "click" and mboxes:
            x0, y0, x1, y1 = mboxes[0]
            mine_actions.append(encode_action_tensor(Action("click", 0.5 * (x0 + x1), 0.5 * (y0 + y1))))
            mine_rids.append(gid)
    assert mine_actions, "Expected at least one Minesweeper click row with mine_bboxes in val split"
    mine_metrics = evaluator.evaluate(
        batches=[
            {
                "generated": torch.stack(mine_actions, dim=0),
                "reference": torch.tensor(mine_rids, dtype=torch.int64).unsqueeze(-1),
            }
        ],
        context={},
    )
    assert mine_metrics["offline_mine_hit"] == pytest.approx(1.0)
    assert mine_metrics["minesweeper_exact_match"] == pytest.approx(0.0)


@pytest.mark.parametrize("text_head", ["char", "vocab"])
def test_hard_negatives_balanced_and_grouped_minibatch(tmp_path: Path, text_head: str) -> None:
    """Verify Phase 3B hard same-type wrong_actions, balanced TYPE share, and multi-mode grouping."""
    clear_metadata_stores()
    ds_root = tmp_path / f"mineos_hardneg_{text_head}"
    build_dataset(
        DatasetBuildConfig(
            root_dir=ds_root,
            train_episodes=40,
            val_episodes=4,
            test_in_dist_episodes=2,
            test_ood_visual_episodes=2,
            test_ood_text_episodes=2,
            image_size=192,
            workers=1,
            generate_previews=False,
        )
    )
    loader = MineOSHyperGANData(
        root=ds_root,
        split="train",
        sampling="random",
        text_head=text_head,
        include_real_image=False,
        include_wrong_action=True,
        include_alt_modes=True,
        hard_negatives=True,
        balanced_sampling=True,
        group_multimode_states=True,
        type_target_prob=0.29,
    )
    gen = torch.Generator().manual_seed(99)
    n_type = 0
    n_tot = 0
    type_same_wrong = 0
    type_total = 0
    click_same_wrong = 0
    click_total = 0
    done_cross = 0
    done_total = 0
    same_state_pairs = 0
    rid_to_state = {int(loader.global_row_ids[i]): int(loader.row_to_state[i]) for i in range(len(loader))}

    for _ in range(15):
        batch = loader(32, generator=gen)
        act = batch["action"]
        wact = batch["wrong_action"]
        a_types = act[:, :3].argmax(dim=-1)
        w_types = wact[:, :3].argmax(dim=-1)
        sids = [rid_to_state[int(r)] for r in batch["row_id"].tolist()]
        assert len(set(sids[:6])) >= min(6, len(set(sids)))
        for s in set(sids):
            c = sids.count(s)
            same_state_pairs += c * (c - 1) // 2
        for i in range(act.shape[0]):
            assert not torch.allclose(act[i], wact[i]), "Hard negative collided identically with real action"
            at = int(a_types[i])
            wt = int(w_types[i])
            n_tot += 1
            if at == 1:
                n_type += 1
                type_total += 1
                if wt == 1:
                    type_same_wrong += 1
            elif at == 0:
                click_total += 1
                if wt == 0:
                    click_same_wrong += 1
            else:
                done_total += 1
                if wt != 2:
                    done_cross += 1

    assert 0.18 <= n_type / n_tot <= 0.42
    assert type_same_wrong / max(1, type_total) >= 0.55
    assert click_same_wrong / max(1, click_total) >= 0.45
    assert done_cross == done_total
    assert same_state_pairs > 0


