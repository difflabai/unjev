"""Checkpoint-agnostic live inference agent for the unjev Generalization Arena.

Supports ANY trained HyperGAN unjev/sm run or checkpoint (`--run runs/<name> --checkpoint best|latest|<path>`),
automatically detecting:
  - Feature backbone: `OneJev1.6-4B`, `OneJev1.6-0.8B`, `Holo-3.1-4B/0.8B` (`JevQKVEncoder` 960x576),
    or `Jev-Visual-101M` (`JevVisual101MEncoder` 640x384).
  - Model family: `sm_models`, `hndl_models` (`concat201`, `fullres606`, `adaln_moe`),
    `nonorm`, and `fullres606_hybrid` (LN-G raw 1/2.65 Q@K + Pure-NoNorm-D).
  - Inference mode: `K=1` single-particle or `K=16 argmax D` critic reranking,
    exposing full particle clouds `(particle_xy, particle_scores, particle_types)` for MP4 video overlays.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

import hypergan as hg
from hypergan.artifacts import _restore_buffers, read_inference_bundle
from hypergan.checkpoints import NoCheckpointsError, _load_verified_torch_state
from hypergan.config import resolve_config
from hypergan.recipes import ComponentGraph, make_prior

from unjev.arena.types import ArenaAction, ArenaObs
from unjev.hndl_models.history import RollingActionHistoryBuffer
from unjev.hndl_models.stream_memory import load_memory_component_from_bundle, step_episode_memory
from unjev.sm_models.action_codec import SmAction, decode_sm_action_objects
from unjev.vlm.qkv_encoder import (
    QKV_4B_MODEL_ID,
    QKV_DEFAULT_MODEL_ID,
    QKV_HOLO_4B_MODEL_ID,
    get_shared_qkv_encoder,
)
from unjev.vlm.visual101m import (
    SM_MODEL_ID,
    get_shared_visual101m_encoder,
)

TAG_TO_MODEL_ID: dict[str, str] = {
    "onejev08b_qkv960": QKV_DEFAULT_MODEL_ID,
    "onejev4b_qkv960": QKV_4B_MODEL_ID,
    "onejev9b_qkv960": "OmniJev/OneJev1.6-9B",
    "holo4b_qkv960": QKV_HOLO_4B_MODEL_ID,
    "holo08b_qkv960": "Hcompany/Holo-3.1-0.8B",
    "holo9b_qkv960": "Hcompany/Holo-3.1-9B",
    "holo35b_qkv960": "Hcompany/Holo4-35B-A3B",
}


def _has_checkpoint_weights(ckpt_dir: Path) -> bool:
    return (ckpt_dir / "state.pt").is_file() or (ckpt_dir / "rank-00000.pt").is_file()


def resolve_run_dir(
    run_dir: str | Path | None = None,
    *,
    hf_repo: str | None = None,
    hf_revision: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Resolve a local run directory or download a Hugging Face model bundle snapshot."""
    has_run = run_dir is not None and str(run_dir).strip() != ""
    has_repo = hf_repo is not None and str(hf_repo).strip() != ""
    if has_run and has_repo:
        raise ValueError("Specify either run_dir or hf_repo, not both.")
    if not has_run and not has_repo:
        raise ValueError("Specify either run_dir or hf_repo.")
    if has_run:
        return Path(run_dir).expanduser().resolve()  # type: ignore[arg-type]

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download checkpoints via hf_repo / --hf-repo. "
            "Install it with: pip install huggingface-hub"
        ) from exc

    repo_id = str(hf_repo).strip()
    dl_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "allow_patterns": [
            "model.pt",
            "model.sha256",
            "config.json",
            "config.toml",
            "manifest.json",
            "eval_summary.json",
            "checkpoints/*",
            "checkpoints/**/*",
        ],
    }
    if hf_revision is not None and str(hf_revision).strip():
        dl_kwargs["revision"] = str(hf_revision).strip()
    if local_files_only:
        dl_kwargs["local_files_only"] = True

    local_path = snapshot_download(**dl_kwargs)
    return Path(local_path).expanduser().resolve()


def resolve_checkpoint_path(run_dir: Path, target: str | None = None) -> Path:
    """Resolve a HyperGAN checkpoint directory or exported EMA bundle from `--run` and `--checkpoint`."""
    run_dir = Path(run_dir).expanduser().resolve()
    if run_dir.is_file():
        return run_dir
    if target is not None and target not in ("latest", "best") and not str(target).isdigit():
        p = Path(target).expanduser().resolve()
        if p.exists():
            return p
    req = str(target) if target is not None else "best"
    try:
        return hg.resolve_checkpoint(run_dir, req)
    except (NoCheckpointsError, ValueError, FileNotFoundError):
        if req == "best":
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
                            val = float(
                                rec.get("result", {}).get("values", {}).get("exact_step_match", -1.0)
                            )
                            if st in saved_steps and val > best_val:
                                best_val = val
                                best_dir = saved_steps[st]
                    except Exception:
                        continue
                if best_dir is not None:
                    return best_dir
            try:
                return hg.resolve_checkpoint(run_dir, "latest")
            except (NoCheckpointsError, ValueError, FileNotFoundError):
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


def _build_critic_module(
    disc_spec: dict[str, Any],
    disc_sd: dict[str, Any],
    disc_bufs: dict[str, Any] | None,
    device: torch.device,
) -> torch.nn.Module:
    disc_graph = (
        ComponentGraph({"discriminator": disc_spec})
        .float()
        .eval()
        .requires_grad_(False)
    )
    disc_graph.models["discriminator"].load_state_dict(disc_sd, strict=True)
    if isinstance(disc_bufs, dict) and disc_bufs:
        _restore_buffers(disc_graph.models["discriminator"], disc_bufs)
    return disc_graph.models["discriminator"].to(device).eval().requires_grad_(False)


def _extract_critic_from_bundle_dict(
    saved: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
) -> torch.nn.Module | None:
    disc_spec = (saved.get("components") or {}).get("discriminator") or (
        config.get("components") or {}
    ).get("discriminator")
    if not isinstance(disc_spec, dict):
        return None

    disc_sd: dict[str, Any] | None = None
    model_states = saved.get("model_states")
    if isinstance(model_states, dict) and isinstance(model_states.get("discriminator"), dict):
        disc_sd = model_states["discriminator"]
    elif isinstance(saved.get("discriminator"), dict):
        disc_sd = saved["discriminator"]
    if not disc_sd:
        return None

    disc_bufs: dict[str, Any] | None = None
    model_buffers = saved.get("model_buffers")
    if isinstance(model_buffers, dict) and isinstance(model_buffers.get("discriminator"), dict):
        disc_bufs = model_buffers["discriminator"]
    elif isinstance(saved.get("discriminator_buffers"), dict):
        disc_bufs = saved["discriminator_buffers"]
    return _build_critic_module(disc_spec, disc_sd, disc_bufs, device)


def _load_critic_from_checkpoint(
    ckpt_path: Path,
    config: dict[str, Any],
    device: torch.device,
    *,
    saved: dict[str, Any] | None = None,
) -> torch.nn.Module | None:
    # Fast path 1: EMA discriminator embedded directly inside a standalone ema-inference model.pt
    if isinstance(saved, dict):
        from_bundle = _extract_critic_from_bundle_dict(saved, config, device)
        if from_bundle is not None:
            return from_bundle

    # Fast path 2: direct standalone model.pt passed without pre-loaded `saved` dict
    if (
        saved is None
        and ckpt_path.is_file()
        and ckpt_path.name not in ("state.pt", "rank-00000.pt")
    ):
        try:
            loaded_bundle, _ = read_inference_bundle(ckpt_path)
            if isinstance(loaded_bundle, dict):
                from_bundle = _extract_critic_from_bundle_dict(loaded_bundle, config, device)
                if from_bundle is not None:
                    return from_bundle
        except Exception:
            pass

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

    prefix = "models.discriminator."
    disc_sd = {k[len(prefix) :]: v for k, v in graph_state.items() if k.startswith(prefix)}
    if not disc_sd:
        return None
    raw_bufs = state.get("buffers", {})
    buf_src = raw_bufs.get("ema_graph") or raw_bufs.get("graph") if isinstance(raw_bufs, dict) else None
    disc_bufs = (
        {k[len(prefix) :]: v for k, v in buf_src.items() if k.startswith(prefix)}
        if isinstance(buf_src, dict)
        else None
    )
    return _build_critic_module(config["components"]["discriminator"], disc_sd, disc_bufs, device)


def _extract_ema_bundle_full(ckpt_path: Path) -> dict[str, Any]:
    """Extract EMA bundle retaining discriminator/eval components across HyperGAN >= 2.4."""
    try:
        from hypergan.checkpoints import extract_ema_bundle as _ckpt_extract

        return _ckpt_extract(ckpt_path, include_evaluation_components=True)
    except TypeError:
        return hg.extract_ema_bundle(ckpt_path)


def _resolve_bundle_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Resolve full training config when discriminator is present, else inference-pruned config.

    Tolerates checkpoints trained with optional external HyperGAN engine plugins (such as
    ``particlestream``) that may not be registered in an inference-only environment.
    """
    try:
        return resolve_config(raw_config)
    except ValueError as exc:
        from hypergan.config import resolve_inference_config

        try:
            return resolve_inference_config(raw_config)
        except ValueError as exc2:
            if (
                "engine" not in raw_config
                or (
                    "Unknown HyperGAN engine" not in str(exc)
                    and "Unknown HyperGAN engine" not in str(exc2)
                )
            ):
                raise
            stripped = {k: v for k, v in raw_config.items() if k != "engine"}
            try:
                resolved = resolve_config(stripped)
            except ValueError:
                resolved = resolve_inference_config(stripped)
            raw_engine = raw_config["engine"]
            resolved["engine"] = dict(raw_engine) if isinstance(raw_engine, dict) else raw_engine
            return resolved


def inspect_and_load_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    *,
    return_memory: bool = False,
) -> tuple[Any, ...]:
    """Load `(generator, prior, critic_or_none, [memory_or_none,] metadata)` from any HyperGAN checkpoint or EMA bundle."""
    ckpt_path = Path(ckpt_path).expanduser().resolve()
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

    critic = _load_critic_from_checkpoint(ckpt_path, config, device, saved=saved)
    memory, mem_name = load_memory_component_from_bundle(saved, config, device)

    jev_comp = (config.get("components") or {}).get("jev_features") or {}
    jev_factory = str(jev_comp.get("factory", ""))
    jev_args = jev_comp.get("args") or {}
    is_qkv = "JevQKVLookup" in jev_factory or hasattr(generator, "attn_channels")
    cache_tag = str(jev_args.get("tag", "onejev08b_qkv960")) if is_qkv else None
    inferred_model_id = (
        TAG_TO_MODEL_ID.get(cache_tag or "", QKV_DEFAULT_MODEL_ID) if is_qkv else SM_MODEL_ID
    )

    gen_cls = generator.__class__.__name__
    crit_cls = critic.__class__.__name__ if critic is not None else "None"
    mem_cls = memory.__class__.__name__ if memory is not None else None
    attn_feat_mode = getattr(generator, "attn_feature_mode", None)
    gen_params = int(sum(p.numel() for p in generator.parameters()))
    crit_params = int(sum(p.numel() for p in critic.parameters())) if critic is not None else 0
    mem_params = int(sum(p.numel() for p in memory.parameters())) if memory is not None else 0

    meta = {
        "run_name": str(config.get("name", ckpt_path.parent.parent.name)),
        "step": int(saved["step"]),
        "checkpoint": str(ckpt_path),
        "has_critic": critic is not None,
        "has_memory": memory is not None,
        "memory_component": mem_name,
        "memory_class": mem_cls,
        "memory_params": mem_params,
        "feature_mode": "qkv" if is_qkv else "visual101m",
        "cache_tag": cache_tag,
        "inferred_model_id": inferred_model_id,
        "generator_class": gen_cls,
        "critic_class": crit_cls,
        "attn_feature_mode": attn_feat_mode,
        "generator_params": gen_params,
        "critic_params": crit_params,
        "arch_label": (
            f"{gen_cls}({attn_feat_mode})+{crit_cls}" if attn_feat_mode else f"{gen_cls}+{crit_cls}"
        ),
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


class ArenaAgent:
    """Checkpoint-agnostic live ParticleGAN + VLM policy implementing `ArenaAgentProtocol`."""

    def __init__(
        self,
        generator: torch.nn.Module,
        prior: torch.nn.Module,
        encoder: Any,
        *,
        critic: torch.nn.Module | None = None,
        memory: torch.nn.Module | None = None,
        is_qkv: bool = True,
        device: torch.device | str = "cuda:1",
        n_particles: int = 16,
        rerank_critic: bool = True,
        seed: int = 42,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.generator = generator
        self.prior = prior
        self.encoder = encoder
        self.critic = critic
        self.memory = memory
        self.is_qkv = bool(is_qkv)
        self.device = torch.device(device)
        self.n_particles = max(1, int(n_particles))
        self.rerank_critic = bool(rerank_critic and critic is not None and self.n_particles > 1)
        self.base_seed = int(seed)
        self.meta: dict[str, Any] = dict(meta or {})
        run_name = str(self.meta.get("run_name", "unjev"))
        step = self.meta.get("step")
        k_tag = f"K={self.n_particles}D" if self.rerank_critic else f"K={self.n_particles}"
        self.name = f"{run_name}@step{step} ({k_tag})" if step is not None else f"{run_name} ({k_tag})"
        self.rng = torch.Generator(device=self.device).manual_seed(self.base_seed)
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

    @classmethod
    def from_run(
        cls,
        run_dir: str | Path | None = None,
        *,
        hf_repo: str | None = None,
        hf_revision: str | None = None,
        checkpoint: str | None = "best",
        device: str | torch.device = "cuda:1",
        n_particles: int = 16,
        rerank_critic: bool = True,
        seed: int = 42,
        model_id: str | None = None,
        local_files_only: bool | None = None,
        encoder: Any | None = None,
    ) -> "ArenaAgent":
        """Load any HyperGAN run/checkpoint or Hugging Face repo and attach its matching live VLM encoder."""
        dev = torch.device(device)
        effective_local_only = (hf_repo is None) if local_files_only is None else bool(local_files_only)
        resolved_dir = resolve_run_dir(
            run_dir,
            hf_repo=hf_repo,
            hf_revision=hf_revision,
            local_files_only=effective_local_only,
        )
        ckpt_path = resolve_checkpoint_path(resolved_dir, checkpoint)
        generator, prior, critic, memory, meta = inspect_and_load_checkpoint(
            ckpt_path, dev, return_memory=True
        )
        if hf_repo is not None:
            meta["hf_repo"] = str(hf_repo)
            if hf_revision is not None:
                meta["hf_revision"] = str(hf_revision)
        is_qkv = meta["feature_mode"] == "qkv"
        resolved_model_id = str(model_id or meta["inferred_model_id"])
        meta["resolved_model_id"] = resolved_model_id

        if encoder is None:
            if is_qkv:
                encoder = get_shared_qkv_encoder(
                    model_id=resolved_model_id,
                    device=dev,
                    local_files_only=effective_local_only,
                )
            else:
                encoder = get_shared_visual101m_encoder(
                    model_id=resolved_model_id,
                    device=dev,
                    local_files_only=effective_local_only,
                )

        return cls(
            generator=generator,
            prior=prior,
            encoder=encoder,
            critic=critic,
            memory=memory,
            is_qkv=is_qkv,
            device=dev,
            n_particles=n_particles,
            rerank_critic=rerank_critic,
            seed=seed,
            meta=meta,
        )

    def reset_episode(self, seed: int | None = None) -> None:
        s = self.base_seed if seed is None else int(seed)
        self.rng = torch.Generator(device=self.device).manual_seed(s)
        self._history.reset()
        self._mem_state = None
        self._episode_start = True

    @torch.inference_mode()
    def act(self, obs: ArenaObs) -> ArenaAction:
        t0 = time.perf_counter()
        img = Image.fromarray(obs.image_rgb, mode="RGB")
        if self.is_qkv:
            feats = self.encoder.encode(
                img, obs.instruction, return_dtype=torch.float32, output_device=self.device
            )
        else:
            feats = self.encoder.encode(
                img,
                obs.instruction,
                return_dtype=torch.float32,
                output_device=self.device,
                use_text_cache=True,
            )

        if self.history_len > 0:
            pa, pm = self._history.as_tensors(device=self.device, dtype=torch.float32, batch_size=1)
            feats = {**feats, "prev_actions": pa, "prev_mask": pm}

        if self.memory is not None:
            ep_reset = torch.tensor([self._episode_start], dtype=torch.bool, device=self.device)
            stream_ctx, self._mem_state = step_episode_memory(
                self.memory, feats, self._mem_state, ep_reset
            )
            self._episode_start = False
            feats = {**feats, "stream_context": stream_ctx}

        k = self.n_particles if (self.rerank_critic or self.n_particles > 1) else 1
        z, _ = self.prior.sample(k, generator=self.rng)  # [K, Z]
        z_in = z.unsqueeze(0)  # [1, K, Z]
        act_vecs = _forward_gen(self.generator, z_in, feats, is_qkv=self.is_qkv).reshape(k, -1)  # [K, 142]

        mask_k = feats["txt_mask"].expand(k, -1)
        cloud: list[SmAction] = decode_sm_action_objects(
            act_vecs,
            instructions=[obs.instruction] * k,
            txt_mask=mask_k,
            unscale_gated_xy=bool(getattr(self.generator, "gate_unused", True)),
        )

        particle_scores: list[float] = []
        best_idx = 0
        if self.critic is not None and k > 1 and self.rerank_critic:
            logits = _forward_crit(
                self.critic, act_vecs, feats, is_qkv=self.is_qkv, repeat_k=k
            ).reshape(-1)
            particle_scores = [float(v) for v in logits.float().cpu().tolist()]
            best_idx = int(np.argmax(particle_scores))

        chosen = cloud[best_idx]
        if self.history_len > 0:
            self._history.push(chosen)
        conf = float(act_vecs[best_idx, : self.num_action_types].float().max().item())
        particle_xy = [(float(a.x), float(a.y)) for a in cloud]
        particle_types = [str(a.type) for a in cloud]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return ArenaAction.from_sm_action(
            chosen,
            confidence=conf,
            particle_xy=particle_xy,
            particle_scores=particle_scores,
            particle_types=particle_types,
            selected_particle=best_idx,
            latency_ms=latency_ms,
        )


class DummyArenaAgent:
    """Deterministic lightweight CPU policy for Arena dry-runs and unit tests."""

    def __init__(
        self,
        *,
        name: str = "dummy-random",
        seed: int = 0,
        policy_fn: Callable[[ArenaObs, np.random.Generator], ArenaAction] | None = None,
    ) -> None:
        self.name = str(name)
        self.base_seed = int(seed)
        self.policy_fn = policy_fn
        self.rng = np.random.default_rng(self.base_seed)

    def reset_episode(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self.base_seed if seed is None else int(seed))

    def act(self, obs: ArenaObs) -> ArenaAction:
        t0 = time.perf_counter()
        if self.policy_fn is not None:
            act = self.policy_fn(obs, self.rng)
            act.latency_ms = (time.perf_counter() - t0) * 1000.0
            return act
        x = float(self.rng.uniform(0.15, 0.85))
        y = float(self.rng.uniform(0.15, 0.85))
        return ArenaAction(
            type="click",
            x=x,
            y=y,
            confidence=0.5,
            particle_xy=[(x, y)],
            particle_types=["click"],
            selected_particle=0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
