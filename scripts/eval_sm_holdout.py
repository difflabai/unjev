#!/usr/bin/env python3
"""Evaluate a trained HyperGAN unjev/sm agent across all holdout benchmarks, live Chromium, and FPS.

Capabilities:
  1. Cached offline evaluation (`K=1`, `K=16` ParticleGAN multimodal diversity, `K=16 argmax D`)
     across splits: `val`, `guiact_test`, `omniact_test`, zero-shot `screenspot_v2`,
     zero-shot `ui_vision`, and `browser_holdout`.
  2. Live closed-loop headless Playwright Chromium rollouts (`640x384`) on
     `episodes/browser_holdout.jsonl` using `JevVisual101MEncoder` (L=0 visual +
     episode-cached text-only `h_txt`), saving summary JSON + rollout filmstrip PNGs.
  3. Live `B=1` `640x384` synced RTX A6000 latency & FPS benchmark (eager &
     `torch.compile(mode="default")`, `K=1` & `K=16 argmax D`).

Usage:
  python scripts/eval_sm_holdout.py \
      --run runs/unjev-sm-101m --checkpoint best --data-root data/unjev/sm \
      --out runs/unjev-sm-101m/holdout_eval --device cuda:0 --benchmark-fps
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

import hypergan as hg
from hypergan.artifacts import _restore_buffers, read_inference_bundle
from hypergan.checkpoints import NoCheckpointsError, _load_verified_torch_state
from hypergan.config import resolve_config
from hypergan.recipes import ComponentGraph, make_prior

from unjev.hndl_models.history import (
    RollingActionHistoryBuffer,
    encode_prev_actions_from_rows,
)
from unjev.hndl_models.stream_memory import (
    load_memory_component_from_bundle,
    slice_episode_mem_state,
    step_episode_memory,
)
from unjev.sm_bridge.data import encode_sm_row_id, render_sm_overlay_image
from unjev.sm_bridge.evaluation import aggregate_sm_scores, score_sm_action
from unjev.sm_env.browser_env import PlaywrightBrowserEnv
from unjev.sm_env.schema import SmAction as EnvSmAction
from unjev.sm_env.schema import SmEpisodeSpec
from unjev.sm_models.action_codec import SmAction, decode_sm_action_objects
from unjev.vlm.qkv_encoder import (
    QKV_4B_MODEL_ID,
    QKV_DEFAULT_MODEL_ID,
    QKV_HOLO_4B_MODEL_ID,
    QKV_SHARDED_LAYOUT,
    JevQKVLookup,
    clear_qkv_cache_stores,
    get_shared_qkv_encoder,
    qkv_cache_metadata_path,
    qkv_cache_safetensors_path,
    qkv_cache_shards_dir,
)
from unjev.vlm.visual101m import (
    SM_MODEL_ID,
    JevVisual101MLookup,
    clear_sm_cache_stores,
    get_shared_visual101m_encoder,
    sm_cache_safetensors_path,
)

_TAG_TO_MODEL_ID: dict[str, str] = {
    "onejev08b_qkv960": QKV_DEFAULT_MODEL_ID,
    "onejev4b_qkv960": QKV_4B_MODEL_ID,
    "onejev9b_qkv960": "OmniJev/OneJev1.6-9B",
    "holo4b_qkv960": QKV_HOLO_4B_MODEL_ID,
    "holo08b_qkv960": "Hcompany/Holo-3.1-0.8B",
    "holo9b_qkv960": "Hcompany/Holo-3.1-9B",
    "holo35b_qkv960": "Hcompany/Holo4-35B-A3B",
}

DEFAULT_OFFLINE_SPLITS = (
    "val",
    "guiact_test",
    "omniact_test",
    "screenspot_v2",
    "ui_vision",
    "browser_holdout",
)


DEFAULT_MAX_RESIDENT_CACHE_BYTES: int = 4 * (1024**3)


def _has_checkpoint_weights(ckpt_dir: Path) -> bool:
    return (ckpt_dir / "state.pt").is_file() or (ckpt_dir / "rank-00000.pt").is_file()


def resolve_checkpoint_path(run_dir: Path, target: str | None = None) -> Path:
    """Resolve a HyperGAN checkpoint directory or exported EMA bundle from `--run` and `--checkpoint`."""
    run_dir = Path(run_dir).expanduser().resolve()
    if target is not None and target not in ("latest", "best") and not str(target).isdigit():
        p = Path(target).expanduser().resolve()
        if p.exists():
            return p
    req = target or "latest"
    try:
        return hg.resolve_checkpoint(run_dir, req)
    except (NoCheckpointsError, ValueError):
        if req == "best":
            # Fallback for federated runs where keep_best metadata isn't indexed on Master:
            # pick the saved checkpoint directory with highest sm_val.exact_step_match, else latest.
            ckpt_root = run_dir / "checkpoints"
            eval_root = run_dir / "metrics" / "evaluations"
            if ckpt_root.is_dir() and eval_root.is_dir():
                saved_steps: dict[int, Path] = {}
                for d in sorted(ckpt_root.iterdir()):
                    if d.is_dir() and "-step-" in d.name and _has_checkpoint_weights(d):
                        try:
                            st = int(d.name.split("-step-")[1].split("-")[0])
                            saved_steps[st] = d
                        except ValueError:
                            pass
                best_val = -1.0
                best_dir: Path | None = None
                for rp in sorted(eval_root.rglob("receipt.json")):
                    try:
                        rec = json.loads(rp.read_text(encoding="utf-8"))
                        if rec.get("metric_id") == "sm_val" and rec.get("status") == "complete":
                            st = int(rec.get("source_step", -1))
                            val = float(rec.get("result", {}).get("values", {}).get("exact_step_match", -1.0))
                            if st in saved_steps and val > best_val:
                                best_val = val
                                best_dir = saved_steps[st]
                    except Exception:
                        continue
                if best_dir is not None:
                    return best_dir
            try:
                return hg.resolve_checkpoint(run_dir, "latest")
            except (NoCheckpointsError, ValueError):
                pass
        manifest = run_dir / "manifest.json"
        if manifest.is_file():
            published = json.loads(manifest.read_text(encoding="utf-8")).get("bundle_path")
            if published:
                cand = run_dir / published
                if cand.exists():
                    return cand
        if (run_dir / "model.pt").is_file():
            return run_dir / "model.pt"
        bundles = sorted(run_dir.glob("bundles/step*/model.pt"))
        if bundles:
            return bundles[-1]
        raise


def _load_critic_from_checkpoint(
    ckpt_path: Path, config: dict[str, Any], device: torch.device
) -> torch.nn.Module | None:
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

    disc_graph = (
        ComponentGraph({"discriminator": config["components"]["discriminator"]})
        .float()
        .eval()
        .requires_grad_(False)
    )
    prefix = "models.discriminator."
    disc_sd = {k[len(prefix) :]: v for k, v in graph_state.items() if k.startswith(prefix)}
    if not disc_sd:
        return None
    disc_graph.models["discriminator"].load_state_dict(disc_sd, strict=True)
    raw_bufs = state.get("buffers", {})
    buf_src = raw_bufs.get("ema_graph") or raw_bufs.get("graph") if isinstance(raw_bufs, dict) else None
    if isinstance(buf_src, dict):
        disc_bufs = {k[len(prefix) :]: v for k, v in buf_src.items() if k.startswith(prefix)}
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


def load_sm_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    *,
    return_memory: bool = False,
) -> tuple[Any, ...]:
    """Load `(generator, prior, critic_or_none, [memory_or_none,] meta)` from a HyperGAN checkpoint or EMA bundle."""
    if ckpt_path.is_dir() or ckpt_path.name in ("state.pt", "rank-00000.pt"):
        saved = _extract_ema_bundle_full(ckpt_path)
    else:
        saved, _ = read_inference_bundle(ckpt_path)
    if saved.get("kind") != "ema-inference":
        raise ValueError(f"Expected HyperGAN checkpoint or ema-inference bundle at {ckpt_path}")

    config = _resolve_bundle_config(saved["config"])
    gen_graph = (
        ComponentGraph({"generator": saved["components"]["generator"]})
        .float()
        .eval()
        .requires_grad_(False)
    )
    gen_graph.models["generator"].load_state_dict(saved["model_states"]["generator"])
    _restore_buffers(gen_graph.models["generator"], saved["model_buffers"]["generator"])
    generator = gen_graph.models["generator"].to(device).eval().requires_grad_(False)

    prior = (
        make_prior(config["prior"], device="cpu", recipe=config.get("recipe"))
        .float()
        .eval()
        .requires_grad_(False)
    )
    prior.load_state_dict(saved["prior"])
    _restore_buffers(prior, saved["prior_buffers"])
    prior = prior.to(device).eval().requires_grad_(False)

    critic = _load_critic_from_checkpoint(ckpt_path, config, device)
    memory, mem_name = load_memory_component_from_bundle(saved, config, device)
    jev_comp = (config.get("components") or {}).get("jev_features") or {}
    jev_factory = str(jev_comp.get("factory", ""))
    jev_args = jev_comp.get("args") or {}
    is_qkv = "JevQKVLookup" in jev_factory or hasattr(generator, "attn_channels")
    cache_tag = str(jev_args.get("tag", "onejev08b_qkv960")) if is_qkv else None
    inferred_model_id = (
        _TAG_TO_MODEL_ID.get(cache_tag or "", QKV_DEFAULT_MODEL_ID) if is_qkv else SM_MODEL_ID
    )
    meta = {
        "step": int(saved["step"]),
        "checkpoint": str(ckpt_path),
        "has_critic": critic is not None,
        "has_memory": memory is not None,
        "memory_component": mem_name,
        "memory_class": memory.__class__.__name__ if memory is not None else None,
        "memory_params": int(sum(p.numel() for p in memory.parameters())) if memory is not None else 0,
        "feature_mode": "qkv" if is_qkv else "visual101m",
        "cache_tag": cache_tag,
        "inferred_model_id": inferred_model_id,
    }
    if return_memory:
        return generator, prior, critic, memory, meta
    return generator, prior, critic, meta


def _forward_gen(
    generator: torch.nn.Module,
    z: torch.Tensor,
    feats: dict[str, torch.Tensor],
    *,
    is_qkv: bool,
) -> torch.Tensor:
    if is_qkv:
        has_sc = getattr(generator, "stream_context_dim", 0) > 0
        if getattr(generator, "history_len", 0) > 0:
            if has_sc:
                return generator(
                    z,
                    feats["attn_grid"],
                    feats["h_vis_grid"],
                    feats["h_txt"],
                    feats["txt_mask"],
                    feats.get("h_ans"),
                    feats.get("prev_actions"),
                    feats.get("prev_mask"),
                    stream_context=feats.get("stream_context"),
                )
            return generator(
                z,
                feats["attn_grid"],
                feats["h_vis_grid"],
                feats["h_txt"],
                feats["txt_mask"],
                feats.get("h_ans"),
                feats.get("prev_actions"),
                feats.get("prev_mask"),
            )
        if has_sc:
            return generator(
                z,
                feats["attn_grid"],
                feats["h_vis_grid"],
                feats["h_txt"],
                feats["txt_mask"],
                feats.get("h_ans"),
                stream_context=feats.get("stream_context"),
            )
        return generator(
            z,
            feats["attn_grid"],
            feats["h_vis_grid"],
            feats["h_txt"],
            feats["txt_mask"],
            feats.get("h_ans"),
        )
    if getattr(generator, "use_h_ans", False):
        return generator(z, feats["h_vis_grid"], feats["h_txt"], feats["txt_mask"], feats.get("h_ans"))
    return generator(z, feats["h_vis_grid"], feats["h_txt"], feats["txt_mask"])


def _forward_crit(
    critic: torch.nn.Module,
    cand: torch.Tensor,
    feats: dict[str, torch.Tensor],
    *,
    is_qkv: bool,
    repeat_k: int = 1,
) -> torch.Tensor:
    def _rep(t: torch.Tensor) -> torch.Tensor:
        return t.repeat_interleave(repeat_k, dim=0) if repeat_k > 1 else t

    if is_qkv:
        h_ans = feats.get("h_ans")
        has_sc = getattr(critic, "stream_context_dim", 0) > 0
        sc = feats.get("stream_context") if has_sc else None
        if getattr(critic, "history_len", 0) > 0:
            pa = feats.get("prev_actions")
            pm = feats.get("prev_mask")
            if has_sc:
                return critic(
                    cand,
                    _rep(feats["attn_grid"]),
                    _rep(feats["h_vis_grid"]),
                    _rep(feats["h_txt"]),
                    _rep(feats["txt_mask"]),
                    _rep(h_ans) if h_ans is not None else None,
                    _rep(pa) if pa is not None else None,
                    _rep(pm) if pm is not None else None,
                    stream_context=_rep(sc) if sc is not None else None,
                )
            return critic(
                cand,
                _rep(feats["attn_grid"]),
                _rep(feats["h_vis_grid"]),
                _rep(feats["h_txt"]),
                _rep(feats["txt_mask"]),
                _rep(h_ans) if h_ans is not None else None,
                _rep(pa) if pa is not None else None,
                _rep(pm) if pm is not None else None,
            )
        if has_sc:
            return critic(
                cand,
                _rep(feats["attn_grid"]),
                _rep(feats["h_vis_grid"]),
                _rep(feats["h_txt"]),
                _rep(feats["txt_mask"]),
                _rep(h_ans) if h_ans is not None else None,
                stream_context=_rep(sc) if sc is not None else None,
            )
        return critic(
            cand,
            _rep(feats["attn_grid"]),
            _rep(feats["h_vis_grid"]),
            _rep(feats["h_txt"]),
            _rep(feats["txt_mask"]),
            _rep(h_ans) if h_ans is not None else None,
        )
    if getattr(critic, "use_h_ans", False):
        h_ans = feats.get("h_ans")
        return critic(
            cand,
            _rep(feats["h_vis_grid"]),
            _rep(feats["h_txt"]),
            _rep(feats["txt_mask"]),
            _rep(h_ans) if h_ans is not None else None,
        )
    return critic(
        cand,
        _rep(feats["h_vis_grid"]),
        _rep(feats["h_txt"]),
        _rep(feats["txt_mask"]),
    )


def _to_env_action(a: SmAction) -> EnvSmAction:
    return EnvSmAction(
        type=a.type,
        x=a.x,
        y=a.y,
        scroll_dy=a.scroll_dy,
        key=a.key if a.type == "key" else "<NONE>",
        text=a.text,
        span_start=a.span_start,
        span_end=a.span_end,
    )


class UnjevSmAgentPolicy:
    """Live ParticleGAN + Jev-Visual-101M policy (L=0 visual + episode-cached text-only h_txt)."""

    def __init__(
        self,
        generator: torch.nn.Module,
        prior: torch.nn.Module,
        encoder: Any,
        *,
        critic: torch.nn.Module | None = None,
        memory: torch.nn.Module | None = None,
        is_qkv: bool = False,
        device: torch.device,
        seed: int = 42,
    ) -> None:
        self.generator = generator
        self.prior = prior
        self.encoder = encoder
        self.critic = critic
        self.memory = memory
        self.is_qkv = bool(is_qkv)
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(int(seed))
        self.history_len = max(
            int(getattr(generator, "history_len", 0)),
            int(getattr(critic, "history_len", 0)) if critic is not None else 0,
        )
        self.num_action_types = int(getattr(generator, "num_action_types", 5))
        self._history = RollingActionHistoryBuffer(
            self.history_len, num_action_types=self.num_action_types
        )
        self._mem_state: Any = None
        self._episode_start: bool = True

    def reset_episode(self) -> None:
        self._history.reset()
        self._mem_state = None
        self._episode_start = True

    def record_action(self, action: SmAction | dict[str, Any]) -> None:
        self._history.push(action)

    @torch.inference_mode()
    def __call__(
        self, image: Image.Image, instruction: str, n_particles: int = 1
    ) -> list[SmAction] | tuple[list[SmAction], list[float]]:
        if self.is_qkv:
            feats = self.encoder.encode(
                image, instruction, return_dtype=torch.float32, output_device=self.device
            )
        else:
            feats = self.encoder.encode(
                image, instruction, return_dtype=torch.float32, output_device=self.device, use_text_cache=True
            )
        if self.history_len > 0:
            pa, pm = self._history.as_tensors(device=self.device, dtype=torch.float32, batch_size=1)
            feats = {**feats, "prev_actions": pa, "prev_mask": pm}
        return self.act_from_features(feats, instruction=instruction, n_particles=n_particles)

    @torch.inference_mode()
    def act_from_features(
        self,
        feats: dict[str, torch.Tensor],
        *,
        instruction: str,
        n_particles: int = 1,
    ) -> list[SmAction] | tuple[list[SmAction], list[float]]:
        if self.memory is not None and "stream_context" not in feats:
            ep_reset = torch.tensor([self._episode_start], dtype=torch.bool, device=self.device)
            stream_ctx, self._mem_state = step_episode_memory(
                self.memory, feats, self._mem_state, ep_reset
            )
            self._episode_start = False
            feats = {**feats, "stream_context": stream_ctx}
        k = int(n_particles)
        z, _ = self.prior.sample(k, generator=self.rng)  # [K, Z]
        z_in = z.unsqueeze(0)  # [1, K, Z]
        act_vecs = _forward_gen(self.generator, z_in, feats, is_qkv=self.is_qkv).reshape(k, -1)  # [K, 142]
        mask_k = feats["txt_mask"].expand(k, -1)
        actions = decode_sm_action_objects(
            act_vecs,
            instructions=[instruction] * k,
            txt_mask=mask_k,
            unscale_gated_xy=bool(getattr(self.generator, "gate_unused", True)),
        )
        if self.critic is not None and k > 1:
            logits = _forward_crit(self.critic, act_vecs, feats, is_qkv=self.is_qkv, repeat_k=k).reshape(-1)
            return actions, logits.float().cpu().tolist()
        return actions


def _load_step_rows(data_root: Path, split: str) -> list[dict[str, Any]]:
    step_path = data_root / "steps" / f"{split}.jsonl"
    if not step_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with step_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                if not rec.get("is_alt_mode", False):
                    rows.append(rec)
    return rows


def _compute_multimodal_diversity(
    rows: list[dict[str, Any]],
    particles_all: list[list[SmAction]],
) -> dict[str, float]:
    pass_hits: list[float] = []
    mode_recalls: list[float] = []
    click_xy_stds: list[float] = []
    unique_types: list[float] = []

    for rec, cloud in zip(rows, particles_all):
        hits = [bool(score_sm_action(a, rec)["exact_match"]) for a in cloud]
        pass_hits.append(1.0 if any(hits) else 0.0)
        unique_types.append(float(len({a.type for a in cloud})))

        click_pts = [(a.x, a.y) for a in cloud if a.type == "click"]
        if len(click_pts) >= 2:
            arr = np.asarray(click_pts, dtype=np.float64)
            click_xy_stds.append(float(np.mean(np.std(arr, axis=0))))

        valids = list(rec.get("valid_actions") or [])
        if len(valids) >= 2:
            covered = 0
            for v in valids:
                single_rec = {"action": rec["action"], "valid_actions": [v], "source": rec.get("source", "")}
                # Check direct match against just this mode
                if any(
                    score_sm_action(a, {**single_rec, "action": {"type": v.get("type", "click"), "x": 0.5, "y": 0.5, "key": v.get("key", ""), "scroll_dy": float(v.get("scroll_dir", 1)), "span_start": int(v.get("span_start", 0) or 0), "span_end": int(v.get("span_end", 0) or 0), "text": str(v.get("text", ""))}})["exact_match"]
                    for a in cloud
                ):
                    covered += 1
            mode_recalls.append(covered / float(len(valids)))

    def _mean(xs: list[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    return {
        "pass_at_k": _mean(pass_hits),
        "multimode_step_count": float(len(mode_recalls)),
        "mean_mode_recall": _mean(mode_recalls),
        "click_xy_std": _mean(click_xy_stds),
        "mean_unique_types": _mean(unique_types),
    }


def _aggregate_by_key(
    rows: list[dict[str, Any]], scores: list[dict[str, Any]], field: str
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec, sc in zip(rows, scores):
        val = rec.get(field)
        if val:
            grouped.setdefault(str(val), []).append(sc)
    return {k: aggregate_sm_scores(v) for k, v in sorted(grouped.items())}


def _should_use_cuda_resident_cache(
    cache_dir: Path,
    split: str,
    *,
    device: torch.device,
    is_qkv: bool,
    cache_tag: str | None = None,
    max_resident_bytes: int = DEFAULT_MAX_RESIDENT_CACHE_BYTES,
) -> bool:
    """Keep small single-file splits GPU-resident for speed; keep sharded/large splits mmap-sliced."""
    if device.type != "cuda":
        return False
    if is_qkv:
        tag = cache_tag or "onejev08b_qkv960"
        meta_path = qkv_cache_metadata_path(cache_dir, tag, split)
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("layout") == QKV_SHARDED_LAYOUT:
                    return False
                size_bytes = meta.get("size_bytes")
                if isinstance(size_bytes, (int, float)) and int(size_bytes) > max_resident_bytes:
                    return False
            except Exception:
                return False
        if qkv_cache_shards_dir(cache_dir, tag, split).is_dir():
            return False
        st_path = qkv_cache_safetensors_path(cache_dir, tag, split)
        if st_path.is_file() and st_path.stat().st_size > max_resident_bytes:
            return False
        return True
    st_path = sm_cache_safetensors_path(cache_dir, split)
    if st_path.is_file() and st_path.stat().st_size > max_resident_bytes:
        return False
    return True


@torch.inference_mode()
def run_cached_offline_split(
    split: str,
    rows: list[dict[str, Any]],
    generator: torch.nn.Module,
    prior: torch.nn.Module,
    critic: torch.nn.Module | None,
    cache_dir: Path,
    *,
    device: torch.device,
    is_qkv: bool = False,
    cache_tag: str | None = None,
    n_particles: int = 16,
    batch_size: int = 64,
    seed: int = 42,
    verify_sha256: bool = True,
    resident_on_cuda: bool | None = None,
    memory: torch.nn.Module | None = None,
) -> dict[str, Any]:
    use_resident_cuda = (
        _should_use_cuda_resident_cache(
            cache_dir,
            split,
            device=device,
            is_qkv=is_qkv,
            cache_tag=cache_tag,
        )
        if resident_on_cuda is None
        else bool(resident_on_cuda and device.type == "cuda")
    )
    if is_qkv:
        lookup: torch.nn.Module = JevQKVLookup(
            cache_dir=str(cache_dir),
            tag=cache_tag or "onejev08b_qkv960",
            split="auto",
            resident_on_cuda=use_resident_cuda,
            resident_on_cpu=False,
            verify_sha256=verify_sha256,
        )
    else:
        lookup = JevVisual101MLookup(
            cache_dir=str(cache_dir),
            split="auto",
            resident_on_cuda=use_resident_cuda,
            resident_on_cpu=False,
            verify_sha256=verify_sha256,
        )

    scores_k1: list[dict[str, Any]] = []
    scores_rerank: list[dict[str, Any]] = []
    particles_all: list[list[SmAction]] = []

    history_len = max(
        int(getattr(generator, "history_len", 0)),
        int(getattr(critic, "history_len", 0)) if critic is not None else 0,
    )
    num_action_types = int(getattr(generator, "num_action_types", 5))

    def _run_batches() -> None:
        rng = torch.Generator(device=device).manual_seed(int(seed))
        global_ids = torch.tensor(
            [encode_sm_row_id(split, int(r["row_id"])) for r in rows], dtype=torch.long, device=device
        )
        if memory is None:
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
                act_bk = _forward_gen(generator, z_bk, feats, is_qkv=is_qkv)  # [B, K, 142/143]

                scores_bk: torch.Tensor | None = None
                if critic is not None and n_particles > 1:
                    flat_act = act_bk.reshape(bsz * n_particles, -1)
                    logits = _forward_crit(critic, flat_act, feats, is_qkv=is_qkv, repeat_k=n_particles).reshape(
                        bsz, n_particles
                    )
                    scores_bk = logits.float().cpu()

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
                    particles_all.append(cloud)
                    scores_k1.append(score_sm_action(cloud[0], rec))
                    if scores_bk is not None:
                        best_k = int(torch.argmax(scores_bk[i]).item())
                        scores_rerank.append(score_sm_action(cloud[best_k], rec))
            return

        # Chronological episode-threaded batched evaluation for models with functional episode memory.
        ep_groups: dict[str, list[tuple[int, int, int]]] = {}
        for orig_idx, rec in enumerate(rows):
            raw_eid = rec.get("episode_id")
            ekey = str(raw_eid) if raw_eid is not None else f"__row_{int(rec['row_id'])}_{orig_idx}"
            st = int(rec.get("step_idx", 0) or 0)
            ep_groups.setdefault(ekey, []).append((st, int(rec["row_id"]), orig_idx))
        episodes: list[list[int]] = [
            [orig_idx for _, _, orig_idx in sorted(entries)]
            for entries in ep_groups.values()
        ]
        episodes.sort(key=len, reverse=True)

        n_total = len(rows)
        k1_buf: list[dict[str, Any] | None] = [None] * n_total
        rk_buf: list[dict[str, Any] | None] = [None] * n_total
        part_buf: list[list[SmAction] | None] = [None] * n_total

        ep_cursor = 0
        n_slots = min(max(1, int(batch_size)), len(episodes))
        slots: list[tuple[int, int] | None] = []
        for _ in range(n_slots):
            slots.append((ep_cursor, 0))
            ep_cursor += 1

        mem_state: Any = None
        while slots:
            active_orig_idx: list[int] = []
            ep_reset_flags: list[bool] = []
            for ep_i, step_off in slots:  # type: ignore[misc]
                active_orig_idx.append(episodes[ep_i][step_off])
                ep_reset_flags.append(step_off == 0)

            bsz = len(active_orig_idx)
            idx_t = torch.tensor(active_orig_idx, dtype=torch.long, device=device)
            gids = global_ids.index_select(0, idx_t)
            sub_rows = [rows[idx] for idx in active_orig_idx]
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

            ep_reset_t = torch.tensor(ep_reset_flags, dtype=torch.bool, device=device)
            stream_ctx, mem_state = step_episode_memory(memory, feats, mem_state, ep_reset_t)
            feats = {**feats, "stream_context": stream_ctx}

            z_flat, _ = prior.sample(bsz * n_particles, generator=rng)
            z_bk = z_flat.view(bsz, n_particles, -1)
            act_bk = _forward_gen(generator, z_bk, feats, is_qkv=is_qkv)

            scores_bk_m: torch.Tensor | None = None
            if critic is not None and n_particles > 1:
                flat_act = act_bk.reshape(bsz * n_particles, -1)
                logits = _forward_crit(critic, flat_act, feats, is_qkv=is_qkv, repeat_k=n_particles).reshape(
                    bsz, n_particles
                )
                scores_bk_m = logits.float().cpu()

            for i, orig_idx in enumerate(active_orig_idx):
                rec = sub_rows[i]
                instr = str(rec.get("instruction", ""))
                mi = feats["txt_mask"][i : i + 1].expand(n_particles, -1)
                cloud = decode_sm_action_objects(
                    act_bk[i],
                    instructions=[instr] * n_particles,
                    txt_mask=mi,
                    unscale_gated_xy=bool(getattr(generator, "gate_unused", True)),
                )
                part_buf[orig_idx] = cloud
                k1_buf[orig_idx] = score_sm_action(cloud[0], rec)
                if scores_bk_m is not None:
                    best_k = int(torch.argmax(scores_bk_m[i]).item())
                    rk_buf[orig_idx] = score_sm_action(cloud[best_k], rec)

            next_slots: list[tuple[int, int] | None] = []
            keep_indices: list[int] = []
            for slot_pos, entry in enumerate(slots):
                assert entry is not None
                ep_i, step_off = entry
                if step_off + 1 < len(episodes[ep_i]):
                    next_slots.append((ep_i, step_off + 1))
                    keep_indices.append(slot_pos)
                elif ep_cursor < len(episodes):
                    next_slots.append((ep_cursor, 0))
                    ep_cursor += 1
                    keep_indices.append(slot_pos)
            if len(keep_indices) != len(slots) and keep_indices:
                mem_state = slice_episode_mem_state(mem_state, keep_indices)
            slots = next_slots

        particles_all.extend(p for p in part_buf if p is not None)
        scores_k1.extend(s for s in k1_buf if s is not None)
        if critic is not None and n_particles > 1:
            scores_rerank.extend(s for s in rk_buf if s is not None)

    try:
        _run_batches()
    finally:
        del lookup
        if is_qkv:
            clear_qkv_cache_stores()
        else:
            clear_sm_cache_stores()
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    res: dict[str, Any] = {
        "split": split,
        "num_rows": len(rows),
        "k1": aggregate_sm_scores(scores_k1),
        "k1_by_bucket": _aggregate_by_key(rows, scores_k1, "holdout_bucket"),
        "k1_by_family": _aggregate_by_key(rows, scores_k1, "task_family"),
        "k1_by_horizon": _aggregate_by_key(rows, scores_k1, "horizon_bucket"),
        f"k{n_particles}_diversity": _compute_multimodal_diversity(rows, particles_all),
    }
    if scores_rerank:
        res[f"k{n_particles}_rerank"] = aggregate_sm_scores(scores_rerank)
        res[f"k{n_particles}_rerank_by_bucket"] = _aggregate_by_key(rows, scores_rerank, "holdout_bucket")
        res[f"k{n_particles}_rerank_by_family"] = _aggregate_by_key(rows, scores_rerank, "task_family")
        res[f"k{n_particles}_rerank_by_horizon"] = _aggregate_by_key(rows, scores_rerank, "horizon_bucket")
    return res


def _save_filmstrip(frames: list[Image.Image], path: Path, tile_w: int = 320, tile_h: int = 192) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    resized = [f.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS) for f in frames]
    strip = Image.new("RGB", (tile_w * len(resized), tile_h), (12, 16, 24))
    for i, tile in enumerate(resized):
        strip.paste(tile, (i * tile_w, 0))
    strip.save(path)


def run_live_browser_rollouts(
    episodes_path: Path,
    policy: UnjevSmAgentPolicy,
    *,
    n_particles: int = 1,
    rerank_critic: bool = False,
    max_episodes: int | None = None,
    filmstrip_dir: Path | None = None,
    max_filmstrips: int = 16,
) -> dict[str, Any]:
    """Run closed-loop interactive Playwright Chromium rollouts on `browser_holdout` episodes."""
    if not episodes_path.is_file():
        raise FileNotFoundError(f"Missing browser holdout episodes file: {episodes_path}")

    episodes: list[SmEpisodeSpec] = []
    with episodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                episodes.append(SmEpisodeSpec.from_dict(json.loads(line)))
    if max_episodes is not None and max_episodes > 0:
        episodes = episodes[: int(max_episodes)]

    results: list[dict[str, Any]] = []
    saved_strips = 0

    with PlaywrightBrowserEnv(width=640, height=384) as env:
        for ep in episodes:
            img, dom_state = env.reset(ep)
            policy.reset_episode()
            max_steps = max(8, int(ep.optimal_steps) + 4)
            goal_reached = bool(dom_state.get("goal_met", False))
            strict_completed = False
            mine_hit = False
            steps_taken = 0
            frames: list[Image.Image] = []
            record_strip = filmstrip_dir is not None and saved_strips < max_filmstrips

            for t in range(max_steps):
                valids = env.get_valid_actions(ep)
                k_call = int(n_particles) if (rerank_critic and n_particles > 1) else 1
                out = policy(img, ep.instruction, n_particles=k_call)
                if isinstance(out, tuple):
                    cand_actions, cand_scores = out
                    best_idx = int(np.argmax(cand_scores))
                    pred = cand_actions[best_idx]
                    cloud = cand_actions
                else:
                    pred = out[0]
                    cloud = out if len(out) > 1 else None

                if record_strip:
                    frames.append(
                        render_sm_overlay_image(
                            img,
                            instruction=ep.instruction,
                            pred_action=pred,
                            valid_actions=[v.to_dict() for v in valids],
                            cloud_actions=cloud,
                            output_width=320,
                            output_height=192,
                            title=f"t={t} [{ep.task_family}/{ep.theme}] {ep.instruction}",
                        )
                    )

                img, dom_state, info = env.step(_to_env_action(pred))
                policy.record_action(pred)
                steps_taken += 1
                if info.get("goal_satisfied", False) or dom_state.get("goal_met", False):
                    goal_reached = True
                if info.get("event") == "mine_hit" or dom_state.get("failed", False):
                    mine_hit = True
                if pred.type == "done":
                    strict_completed = bool(info.get("goal_satisfied", False))
                    break
                if info.get("terminated", False):
                    break

            if record_strip and frames:
                status_tag = "PASS" if strict_completed else ("GOAL" if goal_reached else "FAIL")
                _save_filmstrip(
                    frames,
                    filmstrip_dir / f"{ep.episode_id}_{ep.task_family}_{ep.theme}_{status_tag}.png",
                )
                saved_strips += 1

            eff = min(1.0, float(ep.optimal_steps) / float(max(1, steps_taken))) if strict_completed else 0.0
            results.append(
                {
                    "episode_id": ep.episode_id,
                    "holdout_bucket": ep.holdout_bucket,
                    "task_family": ep.task_family,
                    "theme": ep.theme,
                    "optimal_steps": int(ep.optimal_steps),
                    "steps_taken": steps_taken,
                    "strict_completed": strict_completed,
                    "goal_reached": goal_reached,
                    "mine_hit": mine_hit,
                    "step_efficiency": eff,
                }
            )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, float]:
        n = len(sub)
        if n == 0:
            return {"episodes": 0.0}
        return {
            "episodes": float(n),
            "strict_completion_rate": sum(1.0 for r in sub if r["strict_completed"]) / n,
            "goal_reached_rate": sum(1.0 for r in sub if r["goal_reached"]) / n,
            "mine_hit_rate": sum(1.0 for r in sub if r["mine_hit"]) / n,
            "mean_steps": sum(float(r["steps_taken"]) for r in sub) / n,
            "mean_step_efficiency": sum(float(r["step_efficiency"]) for r in sub) / n,
        }

    by_bucket: dict[str, list[dict[str, Any]]] = {}
    by_family: dict[str, list[dict[str, Any]]] = {}
    by_theme: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_bucket.setdefault(r["holdout_bucket"], []).append(r)
        by_family.setdefault(r["task_family"], []).append(r)
        by_theme.setdefault(r["theme"], []).append(r)

    return {
        "overall": _agg(results),
        "by_bucket": {k: _agg(v) for k, v in sorted(by_bucket.items())},
        "by_family": {k: _agg(v) for k, v in sorted(by_family.items())},
        "by_theme": {k: _agg(v) for k, v in sorted(by_theme.items())},
        "text_cache_stats": getattr(policy.encoder, "text_cache_stats", {}),
    }


@torch.no_grad()
def run_live_fps_benchmark(
    generator: torch.nn.Module,
    prior: torch.nn.Module,
    critic: torch.nn.Module | None,
    *,
    model_id: str,
    device: torch.device,
    is_qkv: bool = False,
    warmup: int = 8,
    iters: int = 40,
    memory: torch.nn.Module | None = None,
) -> dict[str, Any]:
    """Measure synced live B=1 VLM + ParticleGAN latency & FPS."""
    if device.type != "cuda":
        return {"skipped": "FPS benchmark requires CUDA"}

    h_img, w_img = (576, 960) if is_qkv else (384, 640)
    dummy_img = Image.fromarray(
        np.random.default_rng(0).integers(0, 255, size=(h_img, w_img, 3), dtype=np.uint8), mode="RGB"
    )
    instr = "Click the Submit button to send your support request."
    results: dict[str, Any] = {}

    if is_qkv:
        enc = get_shared_qkv_encoder(model_id=model_id, device=device, local_files_only=True)
        for mode_name, do_compile in (("eager", False), ("compiled_default", True)):
            g_fn = torch.compile(generator, mode="default") if do_compile else generator
            d_fn = torch.compile(critic, mode="default") if (do_compile and critic is not None) else critic
            rng = torch.Generator(device=device).manual_seed(7)
            for k in (1, 16):
                if k > 1 and d_fn is None:
                    continue
                bench_mem_state: Any = None
                reset_false = torch.zeros((1,), dtype=torch.bool, device=device)

                def _step_qkv() -> None:
                    nonlocal bench_mem_state
                    feats = enc.encode(dummy_img, instr, return_dtype=torch.float32, output_device=device)
                    if memory is not None:
                        sc, bench_mem_state = step_episode_memory(
                            memory, feats, bench_mem_state, reset_false
                        )
                        feats = {**feats, "stream_context": sc}
                    z, _ = prior.sample(k, generator=rng)
                    acts = _forward_gen(g_fn, z.unsqueeze(0), feats, is_qkv=True).squeeze(0)
                    if k > 1 and d_fn is not None:
                        scores = _forward_crit(d_fn, acts, feats, is_qkv=True, repeat_k=k).reshape(-1)
                        _ = int(torch.argmax(scores).item())

                for _ in range(warmup):
                    _step_qkv()
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    _step_qkv()
                torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
                results[f"{mode_name}_k{k}"] = {
                    "ms_per_frame": round(dt_ms, 3),
                    "fps": round(1000.0 / max(1e-6, dt_ms), 2),
                }
        return results

    for mode_name, do_compile in (("eager", False), ("compiled_default", True)):
        enc = get_shared_visual101m_encoder(
            model_id=model_id, device=device, compile_visual=do_compile, local_files_only=True
        )
        # Prime episode text cache once (steady-state closed-loop control)
        h_txt, txt_mask = enc.encode_text(instr, return_dtype=torch.float32, output_device=device, use_cache=True)
        g_fn = torch.compile(generator, mode="default") if do_compile else generator
        d_fn = (
            torch.compile(critic, mode="default")
            if (do_compile and critic is not None)
            else critic
        )
        rng = torch.Generator(device=device).manual_seed(7)

        for k in (1, 16):
            if k > 1 and d_fn is None:
                continue

            def _step() -> None:
                h_vis = enc.encode_image(dummy_img, return_dtype=torch.float32, output_device=device)
                z, _ = prior.sample(k, generator=rng)
                acts = g_fn(z.unsqueeze(0), h_vis, h_txt, txt_mask).squeeze(0)
                if k > 1 and d_fn is not None:
                    scores = d_fn(
                        acts,
                        h_vis.expand(k, -1, -1),
                        h_txt.expand(k, -1, -1),
                        txt_mask.expand(k, -1),
                    ).reshape(-1)
                    _ = int(torch.argmax(scores).item())

            for _ in range(warmup):
                _step()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                _step()
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
            results[f"{mode_name}_k{k}"] = {
                "ms_per_frame": round(dt_ms, 3),
                "fps": round(1000.0 / max(1e-6, dt_ms), 2),
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate unjev/sm HyperGAN ParticleGAN agent.")
    parser.add_argument("--run", type=Path, required=True, help="HyperGAN run directory")
    parser.add_argument("--checkpoint", type=str, default="best", help="Checkpoint selector: best, latest, step, or path")
    parser.add_argument("--data-root", type=Path, default=Path("data/unjev/sm"), help="Dataset root dir")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override Jev-Visual-101M safetensors cache dir")
    parser.add_argument("--model-id", type=str, default=None, help="Override HuggingFace backbone ID for live VLM")
    parser.add_argument("--cache-tag", type=str, default=None, help="Override QKV cache tag (inferred from checkpoint)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory for JSON report & filmstrips")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--splits", type=str, default=",".join(DEFAULT_OFFLINE_SPLITS))
    parser.add_argument("--n-particles", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional cap on live Chromium episodes")
    parser.add_argument("--skip-offline", action="store_true")
    parser.add_argument("--skip-closed-loop", action="store_true")
    parser.add_argument("--benchmark-fps", action="store_true")
    parser.add_argument("--no-verify-sha256", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(args.device)
    run_dir = args.run.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    cache_dir = (args.cache_dir or (data_root / "cache")).expanduser().resolve()
    out_dir = (args.out or (run_dir / "holdout_eval")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = resolve_checkpoint_path(run_dir, args.checkpoint)
    generator, prior, critic, memory, meta = load_sm_checkpoint(ckpt_path, device, return_memory=True)
    is_qkv = meta.get("feature_mode") == "qkv"
    cache_tag = args.cache_tag or meta.get("cache_tag")
    live_model_id = args.model_id or meta.get("inferred_model_id") or SM_MODEL_ID
    report: dict[str, Any] = {
        "meta": meta,
        "data_root": str(data_root),
        "device": str(device),
        "n_particles": int(args.n_particles),
        "live_model_id": live_model_id,
    }

    if not args.skip_offline:
        offline_results: dict[str, Any] = {}
        for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
            rows = _load_step_rows(data_root, split)
            if not rows:
                continue
            t0 = time.perf_counter()
            res = run_cached_offline_split(
                split,
                rows,
                generator,
                prior,
                critic,
                cache_dir,
                device=device,
                is_qkv=is_qkv,
                cache_tag=cache_tag,
                n_particles=int(args.n_particles),
                batch_size=int(args.batch_size),
                seed=int(args.seed),
                verify_sha256=not args.no_verify_sha256,
                memory=memory,
            )
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            offline_results[split] = res
            k1_em = res["k1"].get("exact_step_match", 0.0)
            rk_key = f"k{args.n_particles}_rerank"
            rk_em = res.get(rk_key, {}).get("exact_step_match", float("nan"))
            print(
                f"[offline:{split}] n={len(rows)} K=1 exact={k1_em:.4f} "
                f"K={args.n_particles} argmaxD exact={rk_em:.4f} "
                f"pass@{args.n_particles}={res[f'k{args.n_particles}_diversity']['pass_at_k']:.4f}"
            )
        report["offline"] = offline_results

    if not args.skip_closed_loop:
        ep_file = data_root / "episodes" / "browser_holdout.jsonl"
        if ep_file.is_file():
            if is_qkv:
                encoder: Any = get_shared_qkv_encoder(
                    model_id=live_model_id, device=device, local_files_only=True
                )
            else:
                encoder = get_shared_visual101m_encoder(
                    model_id=live_model_id, device=device, compile_visual=False, local_files_only=True
                )
            policy = UnjevSmAgentPolicy(
                generator,
                prior,
                encoder,
                critic=critic,
                memory=memory,
                is_qkv=is_qkv,
                device=device,
                seed=int(args.seed),
            )
            cl_k1 = run_live_browser_rollouts(
                ep_file,
                policy,
                n_particles=1,
                rerank_critic=False,
                max_episodes=args.max_episodes,
                filmstrip_dir=out_dir / "filmstrips_k1",
            )
            print(
                f"[closed_loop:K=1] strict={cl_k1['overall'].get('strict_completion_rate', 0.0):.4f} "
                f"goal={cl_k1['overall'].get('goal_reached_rate', 0.0):.4f}"
            )
            cl_report: dict[str, Any] = {"k1": cl_k1}
            if critic is not None and int(args.n_particles) > 1:
                cl_rk = run_live_browser_rollouts(
                    ep_file,
                    policy,
                    n_particles=int(args.n_particles),
                    rerank_critic=True,
                    max_episodes=args.max_episodes,
                    filmstrip_dir=out_dir / f"filmstrips_k{args.n_particles}_rerank",
                )
                print(
                    f"[closed_loop:K={args.n_particles}_rerank] "
                    f"strict={cl_rk['overall'].get('strict_completion_rate', 0.0):.4f} "
                    f"goal={cl_rk['overall'].get('goal_reached_rate', 0.0):.4f}"
                )
                cl_report[f"k{args.n_particles}_rerank"] = cl_rk
            report["closed_loop_browser_holdout"] = cl_report

    if args.benchmark_fps:
        fps_report = run_live_fps_benchmark(
            generator, prior, critic, model_id=live_model_id, device=device, is_qkv=is_qkv, memory=memory
        )
        print("[fps]", json.dumps(fps_report))
        report["fps_benchmark"] = fps_report

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote sm holdout evaluation summary to {summary_path}")


if __name__ == "__main__":
    main()
