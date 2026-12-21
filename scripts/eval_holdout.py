#!/usr/bin/env python3
"""Evaluate a trained HyperGAN unjev agent on MineOS test_holdout (offline + live closed-loop).

Loads the EMA generator + particle prior (and optionally the critic for K-particle reranking)
from a HyperGAN run directory or checkpoint, pairs with live frozen BF16 `JevFeatureEncoder`
(or cached safetensors features for fast offline eval), and runs:
  1. Offline holdout evaluation (`K=1` single-particle & `K=16` ParticleGAN diversity/coverage)
  2. Closed-loop interactive playable MineOS holdout rollouts (`K=1` & `K=16 argmax D`),
     saving summary JSON and human-inspectable rollout filmstrip PNGs.

Usage:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_holdout.py \
      --run runs/mineos-xs --checkpoint best --data-root data/unjev/xs \
      --out runs/mineos-xs/holdout_eval --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

import hypergan as hg
from hypergan.artifacts import _restore_buffers, read_inference_bundle
from hypergan.checkpoints import NoCheckpointsError, _load_verified_torch_state
from hypergan.config import resolve_config
from hypergan.recipes import ComponentGraph, make_prior

from unjev.data.loader import MineOSEpisodeDataset, MineOSStepDataset
from unjev.env.schema import Action
from unjev.eval.offline import evaluate_offline, evaluate_offline_predictions
from unjev.eval.rollout import evaluate_closed_loop
from unjev.models.action_codec import decode_action_objects
from unjev.vlm.cache_lookup import JevFeatureLookup, encode_row_id
from unjev.vlm.encoder import get_shared_jev_encoder


def resolve_checkpoint_path(run_dir: Path, target: str | None = None) -> Path:
    """Resolve a HyperGAN checkpoint dir or exported EMA bundle from `--run` and `--checkpoint`."""
    if target is not None and target not in ("latest", "best") and not target.isdigit():
        p = Path(target).expanduser().resolve()
        if p.exists():
            return p
    req = target or "latest"
    try:
        return hg.resolve_checkpoint(run_dir, req)
    except NoCheckpointsError:
        if req == "best":
            try:
                return hg.resolve_checkpoint(run_dir, "latest")
            except NoCheckpointsError:
                pass
        manifest = run_dir / "manifest.json"
        if manifest.is_file():
            published = json.loads(manifest.read_text(encoding="utf-8")).get("bundle_path")
            if published:
                return run_dir / published
        if (run_dir / "model.pt").is_file():
            return run_dir / "model.pt"
        bundles = sorted(run_dir.glob("bundles/step*/model.pt"))
        if bundles:
            return bundles[-1]
        raise


def _load_critic_from_checkpoint(
    ckpt_path: Path, config: dict[str, Any], device: torch.device
) -> torch.nn.Module | None:
    """Load EMA or live discriminator weights from a durable HyperGAN checkpoint if available."""
    if "discriminator" not in config.get("components", {}):
        return None
    state_file: Path | None = None
    if ckpt_path.is_dir():
        for name in ("state.pt", "rank-00000.pt"):
            cand = ckpt_path / name
            if cand.is_file():
                state_file = cand
                break
    elif ckpt_path.name in ("state.pt", "rank-00000.pt"):
        state_file = ckpt_path
    if state_file is None:
        return None

    state = _load_verified_torch_state(state_file, wrap_load_errors=False)
    if not isinstance(state, dict):
        return None
    graph_state = state.get("ema_graph") or state.get("graph")
    if not isinstance(graph_state, dict):
        return None

    disc_graph = ComponentGraph({"discriminator": config["components"]["discriminator"]}).float().eval().requires_grad_(False)
    prefix = "models.discriminator."
    disc_sd = {k[len(prefix):]: v for k, v in graph_state.items() if k.startswith(prefix)}
    if not disc_sd:
        return None
    disc_graph.models["discriminator"].load_state_dict(disc_sd, strict=True)
    raw_bufs = state.get("buffers", {})
    buf_src = raw_bufs.get("ema_graph") or raw_bufs.get("graph") if isinstance(raw_bufs, dict) else None
    if isinstance(buf_src, dict):
        disc_bufs = {k[len(prefix):]: v for k, v in buf_src.items() if k.startswith(prefix)}
        if disc_bufs:
            _restore_buffers(disc_graph.models["discriminator"], disc_bufs)
    return disc_graph.models["discriminator"].to(device).eval().requires_grad_(False)


def _extract_ema_bundle_full(ckpt_path: Path) -> dict[str, Any]:
    """Extract EMA bundle retaining discriminator/eval components across HyperGAN >= 2.4."""
    try:
        from hypergan.checkpoints import extract_ema_bundle as _ckpt_extract

        return _ckpt_extract(ckpt_path, include_evaluation_components=True)
    except TypeError:
        return hg.extract_ema_bundle(ckpt_path)


def _resolve_bundle_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Resolve full training config when discriminator is present, else inference-pruned config."""
    try:
        return resolve_config(raw_config)
    except ValueError:
        from hypergan.config import resolve_inference_config

        return resolve_inference_config(raw_config)


def load_unjev_checkpoint(
    ckpt_path: Path, device: torch.device
) -> tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module | None, dict[str, Any]]:
    """Load `(generator, prior, critic_or_none, meta)` from a HyperGAN checkpoint or EMA bundle."""
    if ckpt_path.is_dir() or ckpt_path.name in ("state.pt", "rank-00000.pt"):
        saved = _extract_ema_bundle_full(ckpt_path)
    else:
        saved, _ = read_inference_bundle(ckpt_path)
    if saved.get("kind") != "ema-inference":
        raise ValueError(f"Expected HyperGAN checkpoint or ema-inference bundle at {ckpt_path}")

    config = _resolve_bundle_config(saved["config"])
    gen_graph = ComponentGraph({"generator": saved["components"]["generator"]}).float().eval().requires_grad_(False)
    gen_graph.models["generator"].load_state_dict(saved["model_states"]["generator"])
    _restore_buffers(gen_graph.models["generator"], saved["model_buffers"]["generator"])
    generator = gen_graph.models["generator"].to(device).eval().requires_grad_(False)

    prior = make_prior(config["prior"], device="cpu", recipe=config.get("recipe")).float().eval().requires_grad_(False)
    prior.load_state_dict(saved["prior"])
    _restore_buffers(prior, saved["prior_buffers"])
    prior = prior.to(device).eval().requires_grad_(False)

    critic = _load_critic_from_checkpoint(ckpt_path, config, device)
    gen_args = (saved["components"]["generator"] or {}).get("args") or {}
    meta = {
        "step": int(saved["step"]),
        "checkpoint": str(ckpt_path),
        "text_head": str(gen_args.get("text_head", "char")),
        "has_critic": critic is not None,
    }
    return generator, prior, critic, meta


class UnjevAgentPolicy:
    """Live ParticleGAN + frozen Jev-Vision-0.8B policy conforming to `unjev.eval` `PolicyFn`."""

    def __init__(
        self,
        generator: torch.nn.Module,
        prior: torch.nn.Module,
        encoder: Any,
        *,
        critic: torch.nn.Module | None = None,
        text_head: str = "char",
        device: torch.device,
        seed: int = 42,
    ) -> None:
        self.generator = generator
        self.prior = prior
        self.encoder = encoder
        self.critic = critic
        self.text_head = str(text_head)
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(int(seed))

    @torch.inference_mode()
    def __call__(
        self, image: Image.Image, instruction: str, n_particles: int = 1
    ) -> list[Action] | tuple[list[Action], list[float]]:
        feats = self.encoder.encode(image, instruction, return_dtype=torch.float32, output_device=self.device)
        return self.act_from_features(feats, n_particles=n_particles)

    @torch.inference_mode()
    def act_from_features(
        self, feats: dict[str, torch.Tensor], n_particles: int = 1
    ) -> list[Action] | tuple[list[Action], list[float]]:
        k = int(n_particles)
        z, _ = self.prior.sample(k, generator=self.rng)  # [K, Z]
        z_in = z.unsqueeze(0)  # [1, K, Z]
        act_vecs = self.generator(
            z_in,
            feats["h_ans"],
            feats["h_vis_grid"],
            feats["h_txt"],
            feats["txt_mask"],
        ).squeeze(0)  # [K, D_action]
        actions = decode_action_objects(act_vecs, text_head=self.text_head, unscale_gated_xy=True)

        if self.critic is not None and k > 1:
            logits = self.critic(
                act_vecs,
                feats["h_ans"].expand(k, -1),
                feats["h_vis_grid"].expand(k, -1, -1),
                feats["h_txt"].expand(k, -1, -1),
                feats["txt_mask"].expand(k, -1),
            ).reshape(-1)
            scores = logits.float().cpu().tolist()
            return actions, scores
        return actions


@torch.inference_mode()
def run_cached_offline_eval(
    dataset: MineOSStepDataset,
    generator: torch.nn.Module,
    prior: torch.nn.Module,
    critic: torch.nn.Module | None,
    cache_dir: Path,
    *,
    text_head: str,
    device: torch.device,
    n_particles: int = 16,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast batched offline evaluation using precomputed Jev safetensors caches (K=1, K=16, rerank)."""
    lookup = JevFeatureLookup(cache_dir=str(cache_dir), split="auto", resident_on_cuda=True)
    rng = torch.Generator(device=device).manual_seed(int(seed))

    rows = [r for r in dataset.rows if not r.get("is_alt_mode", False)]
    row_ids_local = [int(r["row_id"]) for r in rows]
    global_ids = torch.tensor(
        [encode_row_id(dataset.split, rid) for rid in row_ids_local], dtype=torch.long, device=device
    )

    preds_k1: list[Action] = []
    preds_rerank: list[Action] = []
    particles_all: list[list[Action]] = []

    for start in range(0, len(rows), batch_size):
        gids = global_ids[start : start + batch_size]
        bsz = int(gids.shape[0])
        feats = lookup(gids)
        z_flat, _ = prior.sample(bsz * n_particles, generator=rng)
        z_bk = z_flat.view(bsz, n_particles, -1)
        act_bk = generator(z_bk, feats["h_ans"], feats["h_vis_grid"], feats["h_txt"], feats["txt_mask"])  # [B, K, D]

        scores_bk: torch.Tensor | None = None
        if critic is not None:
            flat_act = act_bk.reshape(bsz * n_particles, -1)
            logits = critic(
                flat_act,
                feats["h_ans"].repeat_interleave(n_particles, dim=0),
                feats["h_vis_grid"].repeat_interleave(n_particles, dim=0),
                feats["h_txt"].repeat_interleave(n_particles, dim=0),
                feats["txt_mask"].repeat_interleave(n_particles, dim=0),
            ).reshape(bsz, n_particles)
            scores_bk = logits.float().cpu()

        for i in range(bsz):
            parts = decode_action_objects(act_bk[i], text_head=text_head, unscale_gated_xy=True)
            particles_all.append(parts)
            preds_k1.append(parts[0])
            if scores_bk is not None:
                best_k = int(scores_bk[i].argmax().item())
                preds_rerank.append(parts[best_k])

    res: dict[str, Any] = {
        "offline_k1_and_diversity": evaluate_offline_predictions(
            dataset, preds_k1, particles_list=particles_all, row_ids=row_ids_local
        ),
    }
    if preds_rerank:
        res["offline_k16_critic_rerank"] = evaluate_offline_predictions(
            dataset, preds_rerank, particles_list=particles_all, row_ids=row_ids_local
        )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="HyperGAN run directory")
    parser.add_argument("--checkpoint", type=str, default="best", help="best | latest | step | path")
    parser.add_argument("--data-root", type=Path, default=Path("data/unjev/xs"))
    parser.add_argument("--split", type=str, default="test_holdout", choices=("val", "test_holdout"))
    parser.add_argument("--out", type=Path, default=None, help="Output directory for JSON + filmstrips")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--n-particles", type=int, default=16)
    parser.add_argument("--max-episodes", type=int, default=None, help="Cap rollout episodes (None = all)")
    parser.add_argument("--max-filmstrips", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--live-offline", action="store_true", help="Run live Jev encoder for offline eval instead of cache")
    parser.add_argument("--skip-closed-loop", action="store_true", help="Run offline holdout eval only")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt_path = resolve_checkpoint_path(args.run.expanduser().resolve(), args.checkpoint)
    generator, prior, critic, meta = load_unjev_checkpoint(ckpt_path, device)
    text_head = meta["text_head"]

    out_dir = (args.out or (args.run / f"holdout_eval_step_{meta['step']:07d}")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[eval_holdout] Loaded step={meta['step']} from {ckpt_path} (text_head={text_head}, has_critic={meta['has_critic']})")

    t0 = time.perf_counter()
    step_ds = MineOSStepDataset(args.data_root, split=args.split, text_head=text_head, include_alt_modes=False, load_images=False)
    cache_file = args.data_root / "cache" / f"jev_vision_08b_384_{args.split}.safetensors"

    encoder = None
    summary: dict[str, Any] = {"meta": meta, "split": args.split, "n_particles": args.n_particles}

    if not args.live_offline and cache_file.is_file():
        print(f"[eval_holdout] Running fast cached offline eval on {len(step_ds)} {args.split} steps (K={args.n_particles})...")
        offline_res = run_cached_offline_eval(
            step_ds,
            generator,
            prior,
            critic,
            args.data_root / "cache",
            text_head=text_head,
            device=device,
            n_particles=args.n_particles,
            seed=args.seed,
        )
        summary.update(offline_res)
    else:
        print(f"[eval_holdout] Running live Jev-Vision-0.8B offline eval on {len(step_ds)} {args.split} steps...")
        encoder = get_shared_jev_encoder(device=device)
        policy = UnjevAgentPolicy(generator, prior, encoder, critic=critic, text_head=text_head, device=device, seed=args.seed)
        summary["offline_k1_and_diversity"] = evaluate_offline(
            step_ds, policy, n_particles=args.n_particles, critic_rerank=False
        )
        if critic is not None:
            policy_rr = UnjevAgentPolicy(generator, prior, encoder, critic=critic, text_head=text_head, device=device, seed=args.seed)
            summary["offline_k16_critic_rerank"] = evaluate_offline(
                step_ds, policy_rr, n_particles=args.n_particles, critic_rerank=True
            )
    print(f"[eval_holdout] Offline eval done in {time.perf_counter() - t0:.1f}s")
    print("  Offline overall (K=1 + diversity):", json.dumps(summary["offline_k1_and_diversity"]["overall"]))

    if not args.skip_closed_loop:
        t1 = time.perf_counter()
        ep_ds = MineOSEpisodeDataset(args.data_root, split=args.split)
        episodes = ep_ds.episodes[: args.max_episodes] if args.max_episodes is not None else ep_ds.episodes
        if encoder is None:
            encoder = get_shared_jev_encoder(device=device)

        print(f"[eval_holdout] Running closed-loop playable rollouts (K=1) on {len(episodes)} {args.split} episodes...")
        policy_k1 = UnjevAgentPolicy(generator, prior, encoder, critic=None, text_head=text_head, device=device, seed=args.seed)
        summary["closed_loop_k1"] = evaluate_closed_loop(
            episodes,
            policy_k1,
            n_particles=1,
            critic_rerank=False,
            save_filmstrips_dir=out_dir / "filmstrips_k1",
            max_filmstrips=args.max_filmstrips,
        )
        print("  Closed-loop K=1 overall:", json.dumps(summary["closed_loop_k1"]["overall"]))

        if critic is not None:
            print(f"[eval_holdout] Running closed-loop playable rollouts (K={args.n_particles} argmax D) on {len(episodes)} episodes...")
            policy_k = UnjevAgentPolicy(generator, prior, encoder, critic=critic, text_head=text_head, device=device, seed=args.seed)
            summary["closed_loop_k16_critic_rerank"] = evaluate_closed_loop(
                episodes,
                policy_k,
                n_particles=args.n_particles,
                critic_rerank=True,
                save_filmstrips_dir=out_dir / f"filmstrips_k{args.n_particles}_rerank",
                max_filmstrips=args.max_filmstrips,
            )
            print(f"  Closed-loop K={args.n_particles} rerank overall:", json.dumps(summary["closed_loop_k16_critic_rerank"]["overall"]))
        print(f"[eval_holdout] Closed-loop eval done in {time.perf_counter() - t1:.1f}s")

    out_json = out_dir / "holdout_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[eval_holdout] Wrote full report to {out_json}")


if __name__ == "__main__":
    main()
